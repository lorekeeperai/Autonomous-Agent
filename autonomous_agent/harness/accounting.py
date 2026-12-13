"""Token and cost accounting for both arms.

The two arms are instrumented completely differently, and that difference is the main
threat to this benchmark's validity.

**Arm B** is an agent CLI subprocess emitting ``--output-format stream-json``, so
its cost is whatever the provider says it is: ``total_cost_usd`` on the terminal
``result`` event, taken verbatim. Tokens come from that event's ``modelUsage``
map, which **replaces** anything accumulated while streaming rather than adding
to it - the per-message ``usage`` blocks are a fallback for a stream that carries
no terminal event.

Cache is counted, always. One call can report ``input_tokens: 2`` against
``cache_creation_input_tokens: 47896``: summing the former alone understates input by
four orders of magnitude, and it does so *asymmetrically*, because injected tool schemas
land in cache creation. An arm with more tools would look free.

**Arm X** is in-process, so there is no stream and no provider-computed cost. It
reports what Strands measures and refuses to guess the rest:

* the graph's ``accumulated_usage`` covers every model-invoking node: ``business``,
  ``architect_design``, ``developer`` and - only when the run implements code - the
  Developer's integration pass (``developer[integration]``);
* the Developer is a graph node like any other role, so its usage arrives by the same
  path as ``business``'s and needs no special case here;
* **cache tokens are not visible at graph level** - see ``usage_from_graph_result``;
* **a trial that crashes produces no ``GraphResult`` at all**, and its tokens are still
  spent. ``autonomous_agent/activity.py`` harvests each role's usage incrementally into
  the ledger and `usage_from_role_harvest` turns that into a ``Usage``. It is a
  **floor**, and it is labelled: arm X has two sources and ``Usage.token_source`` says
  which one produced a row, because a fallback that cannot be told apart from a
  measurement outranks it by default.

Arm X's token total is therefore a total for uncached input and output, and
``partial`` is reserved for the cases that really are floors: reporting a zero as if it
were a measurement would make the pipeline look cheaper the more work it delegated,
which is exactly backwards. That is also why ``cache_unmeasured`` exists - the cache gap
must not read as "no cache was used". ``developer_invocations`` is measured alongside,
so the size of any gap is visible.

**Arm X's dollars are modelled here, and the model is cache-aware on purpose.**
``modelled_cost_usd`` prices cache reads and cache writes at their own rates
rather than at the base input rate. Arm B's billed figure already does, so a
flat input rate would compare a cache-aware number against a cache-blind one and
overstate arm X wherever it reads cache. The model deliberately
stays out of ``Metrics.cost_usd``; see that field's comment.

Arm naming: the ungrounded single agent is arm A, the grounded single agent is arm B, the
pipeline is arm X.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

# The one thing both arms' failure classifiers must agree on, imported rather than copied:
# a *second copy* of "what counts as an in-band error" is how the two arms' numbers would stop
# meaning the same thing, which is the comparability `activity._is_error_result` exists to hold.
from autonomous_agent.activity import has_in_band_error

# The second, and the same argument: `attribute_to_configured_model` has to resolve a recorded role name
# to the model it ran on, and a fan-out child records under `developer[S1]`. Re-deriving that shape here
# would put a second parser of the convention in the tree, which is how it would come apart.
from autonomous_agent.config import INTEGRATION_LABEL, role_family


@dataclass
class ModelUsage:
    """Token counts for **one model** within one trial, plus which list prices it.

    Arm B can in principle spend on more than one model in a single invocation, and the
    aggregate in ``Usage`` cannot express that: two models at different rates summed into
    one bucket can only be priced by picking one of the rates. This record makes a
    mixed-model trial priceable, and keeps provenance (which model, which provider) on disk.

    ``provider`` is the field that selects a price list, and it is why this is worth
    persisting: the agent CLI reports ``"bedrock"`` here while computing ``reported_cost_usd``
    on Anthropic's first-party list. A reader with only the dollar figure cannot tell those
    apart; a reader with this record can.
    """

    #: As the provider reports it - `us.anthropic.claude-opus-5`, an inference-profile id.
    #: Deliberately not the bare `claude-opus-5` that per-message events carry: the two
    #: spellings coexist in one stream, so anything that joins the two surfaces by string
    #: finds nothing. Both are kept rather than reconciled.
    model_id: str = ""
    #: `"bedrock"` | `"anthropic"` | `""` when the stream did not say.
    provider: str = ""
    #: The alias the provider considers canonical, e.g. `claude-opus-5`. This is what the
    #: rate lookup keys on, after normalising, because it drops the geo prefix.
    canonical_model: str = ""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    #: The provider's **own** cost figure for this model, verbatim. Named `reported_`
    #: rather than `cost_` because it is a claim by the reporter and not necessarily a
    #: charge: on Bedrock traffic the CLI fills it from Anthropic's first-party list. Never
    #: summed into `Metrics.cost_usd` here; that field keeps holding `total_cost_usd`.
    reported_cost_usd: float | None = None

    #: True when these tokens were **assigned** to this model from configuration rather than
    #: **reported** against it by the provider. The two arms differ here and the difference
    #: is not cosmetic: arm B's provider names the model per call, while arm X's model id can
    #: only come from `Settings.model_for(role)` because Strands stores none. Attribution is
    #: exact under two conditions - `RoleModel` is frozen, and retry re-issues the same call
    #: rather than falling back to another model - but it describes the *configuration*, so if
    #: a future SDK added model fallback, arm B would follow reality and this would not.
    attributed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "canonical_model": self.canonical_model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "reported_cost_usd": self.reported_cost_usd,
            "attributed": self.attributed,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelUsage:
        """Every key optional. The provider's payload is not this harness's schema.

        A `modelUsage` entry carrying only the four token counts is a real shape and must
        parse rather than raise.
        """
        return cls(
            model_id=payload.get("model_id") or "",
            provider=payload.get("provider") or "",
            canonical_model=payload.get("canonical_model") or "",
            input_tokens=payload.get("input_tokens") or 0,
            output_tokens=payload.get("output_tokens") or 0,
            cache_read_tokens=payload.get("cache_read_tokens") or 0,
            cache_creation_tokens=payload.get("cache_creation_tokens") or 0,
            reported_cost_usd=payload.get("reported_cost_usd"),
            attributed=bool(payload.get("attributed")),
        )


#: ``Usage.token_source`` - **which instrument produced the counts**, recorded because arm X
#: has two and they are not equally good. The empty string is the default and means
#: *unrecorded*: a journal row without the field makes no claim about either source, and a
#: reader must not read absence as one. Kept as a plain string rather
#: than an enum so a hand-edited journal or a third source all load.
TOKEN_SOURCE_UNRECORDED = ""
#: Read off the Strands ``GraphResult`` - authoritative, and the only source for a completed
#: trial. `usage_from_graph_result`.
TOKEN_SOURCE_GRAPH = "graph_result"
#: Harvested per role from the ledger while the run was still going - a **floor**, and the
#: crash path's only source. `usage_from_role_harvest`.
TOKEN_SOURCE_ROLE_HARVEST = "role_harvest"
#: The harvest was consulted and held nothing, so the zeros below are not a measurement. This
#: is the value that separates "we have nothing" from "we have everything up to the crash",
#: both of which are `partial`.
TOKEN_SOURCE_UNMEASURED = "unmeasured"
#: Arm B's **per-message accumulation**, published because no terminal `result` event ever
#: assigned over it. `parse_stream` keeps each `assistant` message's own `usage` as it goes and
#: lets the terminal event replace the lot; when that event never arrives, the accumulation is
#: what gets journalled. That is not a rare shape - it is precisely what `abx_harness.run_agent_arm`
#: salvages out of `subprocess.TimeoutExpired` (a timed-out trial has still
#: been paid for, so its partial stdout is parsed like any other stream).
#:
#: **It is not a floor, and it is not an aggregate.** The CLI writes one `assistant`
#: event per content block and each repeats its message's usage, so `parse_stream` keeps one usage
#: per `message.id` - the last; that per-message sum equals a `result` event's
#: input, cache-read and cache-write counters. Output is the other half: a message's usage
#: in the stream is the placeholder of its first chunk, so it is estimated from what the stream
#: holds - see `OUTPUT_CHARS_PER_TOKEN` - and
#: `Usage.output_estimated` says so. The record is `partial` and priced as an estimate:
#: whatever was in flight when the stream was cut is not in it. `_token_log_line` renders this
#: source as "not an aggregate" rather than with the "floor" wording of the other partial sources.
TOKEN_SOURCE_STREAM_ACCUMULATION = "stream_accumulation"

#: Characters of visible output - text, a tool call's input as JSON, shown thinking - per output
#: token, and characters of a hidden thinking block's signature per thinking token:
#: what `parse_stream` divides by when a message of a truncated stream carries no
#: final usage. An estimate for one model generation's tokenizer and one CLI's stream
#: shape - which is why the record says `output_estimated` rather than passing it off as a count.
OUTPUT_CHARS_PER_TOKEN = 2.25
SIGNATURE_CHARS_PER_TOKEN = 4.5

#: Harvested token keys this module can price, most-preferred spelling first, mapped to the flat
#: counter each feeds. Strands' ``Usage`` TypedDict spells cache creation ``cacheWriteInputTokens``
#: and the agent CLI spells it ``cacheCreationInputTokens``; a dict carrying both is one number
#: twice, so **the first spelling present wins** and the rest of that row is skipped - the same
#: rule, for the same reason, as `usage_from_graph_result._cache_of`. The snake_case spellings are
#: here because `usage_by_role` already writes them into `Usage.by_role` and a harvest that
#: normalises upstream must not be read as an unknown key.
#:
#: This table is not a filter: `usage_from_role_harvest` copies every other key it is given into
#: `by_role` verbatim. It only says which keys have a **rate** attached and may therefore be summed
#: into a flat counter.
HARVESTED_TOKEN_KEYS: dict[str, tuple[str, ...]] = {
    "input_tokens": ("inputTokens", "input_tokens"),
    "output_tokens": ("outputTokens", "output_tokens"),
    "cache_read_tokens": ("cacheReadInputTokens", "cache_read_tokens"),
    "cache_creation_tokens": (
        "cacheWriteInputTokens",
        "cacheCreationInputTokens",
        "cache_creation_tokens",
    ),
}

#: The two counters whose absence means the instrument was blind rather than that nothing was
#: cached - see `Usage.cache_unmeasured`.
_HARVESTED_CACHE_FIELDS = ("cache_read_tokens", "cache_creation_tokens")


@dataclass
class Usage:
    """Token counts for one arm of one trial."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    #: Per-model breakdown when the provider reported one, else empty. **Empty is not
    #: "one model" and not "no spend"** - it is "not measured", which is permanently the
    #: case for arm X (Strands' `accumulated_usage` is a flat dict with no model key).
    #: The flat counters above stay authoritative precisely because of that asymmetry:
    #: deriving them from this list would zero out every arm-X figure on record.
    models: list[ModelUsage] = field(default_factory=list)

    #: Every distinct model the run was **configured** to use, recorded at run time. Kept
    #: separately from `models` because it answers a different question: `models` says where
    #: the tokens went, this says what was configured. They come apart in exactly the case
    #: that matters - a mixed-tier `[models.<role>]` config, where the models are known but
    #: the per-role token split is not captured, so no honest per-model figure exists. Then
    #: `models` is empty and this is not, and anything pricing the trial has to say so
    #: instead of quietly charging the whole aggregate at one model's rate.
    models_configured: list[str] = field(default_factory=list)

    #: `{role: {token counts}}` when the source could report per-role spend. Arm X only; arm B
    #: is one agent and has no roles. This is what makes a mixed-tier config priceable rather
    #: than refused - each role's tokens can go to its own model's rate card - and it is also
    #: the answer to the question the benchmark exists to ask, which is *where* the pipeline's
    #: cost goes. Its sums are the **more** correct total where they disagree with the flat
    #: counters above: see `usage_by_role` for why the graph-level pair double-counts a
    #: revisited node and this does not.
    by_role: dict[str, dict[str, int]] = field(default_factory=dict)

    #: True when the counts above are known to be a floor rather than a total:
    #: a zero total, arm B falling back to the result event's
    #: non-aggregate `usage` block, and **a crashed trial's per-role harvest**, which covers
    #: every completed model call and misses whatever was in flight. `token_source` is the
    #: field that tells a floor of zero from a floor with counts.
    partial: bool = False
    #: Model invocations known to be missing from the counts above.
    unaccounted_invocations: int = 0

    #: Which instrument produced the counts - one of the `TOKEN_SOURCE_*` constants. **A
    #: fallback must never silently outrank a real measurement**: arm X has two sources
    #: (the `GraphResult`, which no crashed trial produces, and the per-role
    #: harvest, which is a floor), and a reader of `trials.jsonl` who cannot tell which
    #: produced a number cannot tell a total from a floor. Same discipline as `cost_usd`
    #: staying None for arm X and `modelled_cost_usd` being a free function: the provenance
    #: travels with the figure rather than being reconstructed from context later. Defaults to
    #: `TOKEN_SOURCE_UNRECORDED` so a journal row without the field loads -
    #: and reads as "the row does not say".
    token_source: str = TOKEN_SOURCE_UNRECORDED

    #: True when the source could not report cache tokens **at all**, so the two cache
    #: counters are zero because nothing was read rather than because nothing was cached.
    #: The distinction is the difference between "the pipeline read no
    #: cache" (a finding) and "this harness cannot see cache reads" (an instrument defect).
    cache_unmeasured: bool = False

    #: Whether `output_tokens` is an estimate - set only on a
    #: `stream_accumulation` record: True when some message had no final usage and its output was
    #: estimated from the stream's content lengths (`OUTPUT_CHARS_PER_TOKEN`), False when every
    #: message's own count stood. None - the key absent from the row - on every other record.
    output_estimated: bool | None = None

    @property
    def total_input_tokens(self) -> int:
        """Every input token that was billed, cache included.

        Cache creation is where an injected tool schema lands, so leaving it out
        hides the cost of giving an arm more tools.
        """
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens

    @property
    def billed_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "total_input_tokens": self.total_input_tokens,
            "billed_tokens": self.billed_tokens,
        }
        if self.partial:
            d["partial"] = True
            d["unaccounted_invocations"] = self.unaccounted_invocations
        if self.cache_unmeasured:
            d["cache_unmeasured"] = True
        if self.output_estimated is not None:
            d["output_estimated"] = self.output_estimated
        # Omitted when unrecorded: a present key is a claim; an
        # absent one is silence.
        if self.token_source:
            d["token_source"] = self.token_source
        # Omitted when absent rather than written as `[]`: an empty list
        # and a missing key would both mean "not measured", and an arm-X row keeps its shape.
        if self.models:
            d["models"] = [m.as_dict() for m in self.models]
        if self.models_configured:
            d["models_configured"] = list(self.models_configured)
        if self.by_role:
            d["by_role"] = {role: dict(counts) for role, counts in sorted(self.by_role.items())}
        return d


# --- pricing: the modelled cost of the arm that has no billed one ------------
#
# **The two arms are on two different price lists, and that is not a rounding
# difference.** Arm B's `cost_usd` is computed by the agent CLI against
# Anthropic's first-party API ($5.00 / $25.00 per MTok for the Opus tier).
# Arm X runs on Amazon Bedrock (`roles/factory.py` builds a `BedrockModel`),
# which AWS prices separately and **higher in-region**. Pricing arm X at
# first-party rates would understate it by
# 10%, i.e. flatter the pipeline on the one axis the benchmark exists to
# measure. The rates below are Bedrock's.
#
# Source, and it is machine-readable rather than a citation:
#
#     https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/index.json
#     products[*].attributes.servicename == "Claude Opus 5 (Amazon Bedrock Edition)"
#     products[*].attributes.regionCode  == "us-east-1"
#     terms.OnDemand[sku][*].priceDimensions[*].pricePerUnit.USD, unit "1M tokens"
#
# Pinned from the published price list.
# `test_bedrock_pricing.py` re-fetches that document and asserts
# every constant below still matches, so a silent AWS price change is one
# command away from being caught rather than discovered in an invoice. It is a
# script and not a test because it needs the network, and the harness suite must
# stay runnable offline and deterministic.
#
# Two dimensions exist per rate and the difference is the cross-region variant:
# "Standard" is in-region, "Standard, Global" is ~9% cheaper and matches
# first-party exactly. This pipeline's model id is `us.anthropic.claude-opus-5`
# - a US **geo** cross-region inference profile, not the `global.` one - so the
# in-region "Standard" column applies. That mapping is the one judgement call
# here; `BEDROCK_GLOBAL_*` below carries the other column so a run that uses a
# `global.` profile can price itself correctly, and the higher rate is the
# default deliberately: understating arm X's cost is the error that favours the
# conclusion, so it is the one not to make by accident.
#
# The cache multipliers are not assumed - they are *derived* from these four
# published rates (0.55/5.50 = 0.1, 6.875/5.50 = 1.25, 11.00/5.50 = 2.0), which
# is a stronger check than a citation because it makes the structure internally
# consistent. `test_bedrock_pricing.py` asserts the division as well.
#
# Change a rate here and nowhere else. Nothing duplicates these literals -
# `BEDROCK_US_EAST_1_RATES` builds its Opus 5 card *from* them rather than
# restating 5.50/27.50, so both pricing functions move together - and
# `test_the_constants_are_used_rather_than_duplicated_literals` enforces it.

#: USD per million uncached input tokens. Bedrock us-east-1, "Million Input
#: Tokens Standard". First-party is $5.00; Bedrock in-region is 10% above it.
INPUT_USD_PER_MTOK = 5.50
#: USD per million output tokens. Bedrock us-east-1, "Million Response Tokens
#: Standard". First-party is $25.00.
OUTPUT_USD_PER_MTOK = 27.50

#: USD per million cache-read tokens. Published directly as "Cache Read Tokens -
#: Standard" ($0.55), which is 0.1x the input rate - the read discount is the
#: single largest cost lever available to arm X.
CACHE_READ_USD_PER_MTOK = 0.55
#: USD per million cache-write tokens at the default 5-minute TTL. Published as
#: "Cache Write Tokens - Standard" ($6.875) = 1.25x input.
CACHE_WRITE_5M_USD_PER_MTOK = 6.875
#: USD per million cache-write tokens at a 1-hour TTL. Published as "Cache Write
#: Tokens (1h TTL) - Standard" ($11.00) = 2x input. `config.py` ships no TTL knob
#: (Bedrock rejects a longer TTL following a shorter one), so a run priced with
#: this constant is a deliberate departure and has to say so.
CACHE_WRITE_1H_USD_PER_MTOK = 11.00

#: The cross-region "Standard, Global" column, for a run on a `global.` inference
#: profile. Identical to Anthropic's first-party rates, which is why arm B's
#: billed figure reproduces exactly under them.
BEDROCK_GLOBAL_INPUT_USD_PER_MTOK = 5.00
BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK = 25.00
BEDROCK_GLOBAL_CACHE_READ_USD_PER_MTOK = 0.50
BEDROCK_GLOBAL_CACHE_WRITE_5M_USD_PER_MTOK = 6.25
BEDROCK_GLOBAL_CACHE_WRITE_1H_USD_PER_MTOK = 10.00

#: Derived from the published rates above rather than asserted, and kept because
#: the structure is what makes the numbers checkable: a future rate that breaks
#: these ratios is a pricing-model change, not a price change.
CACHE_READ_MULTIPLIER = CACHE_READ_USD_PER_MTOK / INPUT_USD_PER_MTOK
CACHE_WRITE_5M_MULTIPLIER = CACHE_WRITE_5M_USD_PER_MTOK / INPUT_USD_PER_MTOK
CACHE_WRITE_1H_MULTIPLIER = CACHE_WRITE_1H_USD_PER_MTOK / INPUT_USD_PER_MTOK

#: Anthropic's first-party list. **Not necessarily what arm B is billed at**: the routing
#: (Bedrock or first-party) is the operator's. This list is what the agent CLI's *own* cost
#: calculator uses, which is why
#: `Metrics.cost_usd` reproduces under these constants. A CLI-reported cost is therefore a
#: **model on this list**, not
#: an invoice - see `first_party_cost_usd`.
ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK = 5.00
ANTHROPIC_FIRST_PARTY_OUTPUT_USD_PER_MTOK = 25.00
ANTHROPIC_FIRST_PARTY_CACHE_READ_USD_PER_MTOK = 0.50
ANTHROPIC_FIRST_PARTY_CACHE_WRITE_5M_USD_PER_MTOK = 6.25

#: Bedrock in-region is a flat premium over first-party on **every** dimension, and
#: that uniformity is load-bearing: it means a cost *ratio* between two arms on the
#: same list is identical whichever list you pick, so the headline number cannot be
#: moved by choosing a price list - only by mixing two. Derived, not asserted;
#: `test_every_bedrock_dimension_is_the_same_premium_over_first_party` checks all four.
BEDROCK_IN_REGION_PREMIUM = INPUT_USD_PER_MTOK / ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK


@dataclass(frozen=True)
class RateCard:
    """One model's Bedrock ``us-east-1`` in-region rates, per million tokens.

    Input and output are carried. The cache dimensions are **derived**, because AWS
    publishes them at exactly 0.1x / 1.25x / 2.0x of each model's own input rate - **with
    one exception**: Claude Fable 5.1 publishes its cache-read rate at 0.025x input
    (0.275 in-region, 0.25 Global), so a card may carry
    the read rate explicitly through ``cache_read_usd_per_mtok_override``. A card without it
    derives. The premium
    over Anthropic's first-party list is *not* uniform and is therefore never derived - see
    `BEDROCK_US_EAST_1_RATES`.

    A card fetched from the Price List API (`autonomous_agent/harness/bedrock_pricing.py`)
    carries the published 5-minute write too, through ``cache_write_5m_usd_per_mtok_override``; a
    card without it derives. The 1-hour write is derived for every card.
    """

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    #: Set only where AWS publishes a cache-read rate that is not 0.1x input. The verifier
    #: (`test_bedrock_pricing.py`) checks such a card against its own ratio
    #: rather than the shared multiplier, so an override is a pinned, checkable fact and not
    #: a way to opt a model out of verification.
    cache_read_usd_per_mtok_override: float | None = None
    #: The published 5-minute cache-write rate when a card was fetched rather than pinned.
    #: None derives 1.25x input, which is what every static card does.
    cache_write_5m_usd_per_mtok_override: float | None = None
    #: The day a static card was read from the price list, ISO, when that is not the tables' own
    #: date; `static_table_source` names it. Not part of the rates: two cards
    #: with the same figures compare equal whatever day they were read.
    price_list_date: str | None = field(default=None, compare=False)

    @property
    def cache_read_usd_per_mtok(self) -> float:
        if self.cache_read_usd_per_mtok_override is not None:
            return self.cache_read_usd_per_mtok_override
        return self.input_usd_per_mtok * CACHE_READ_MULTIPLIER

    @property
    def cache_write_5m_usd_per_mtok(self) -> float:
        if self.cache_write_5m_usd_per_mtok_override is not None:
            return self.cache_write_5m_usd_per_mtok_override
        return self.input_usd_per_mtok * CACHE_WRITE_5M_MULTIPLIER

    @property
    def cache_write_1h_usd_per_mtok(self) -> float:
        return self.input_usd_per_mtok * CACHE_WRITE_1H_MULTIPLIER


#: Bedrock `us-east-1` in-region rates by canonical model name, from the same published
#: document as the Opus constants above.
#:
#: **The in-region premium over first-party is not uniform across models, and assuming it
#: is would misprice a trial by 50%.** Measured: Opus 5, Sonnet 4.6 and Haiku 4.5 are each
#: exactly 1.10x their first-party rate, but **Sonnet 5 is 0.733x** ($2.20 against a $3.00
#: list) - because AWS publishes 1.10x Anthropic's *introductory* $2.00/$10.00 rather than
#: 1.10x the list price. So every model gets its own pinned anchor and nothing is scaled.
#:
#: AWS also files these under three different dimension-naming schemes - `Standard`
#: (Opus 4.7/4.8/5, Sonnet 5), `Regional` (Haiku 4.5) and `Regional CRIS` (Sonnet 4.6,
#: alone among current models) - so a verifier that reuses one scheme reports ABSENT for
#: the others rather than MISMATCH, which is the failure mode that looks like success.
BEDROCK_US_EAST_1_RATES: dict[str, RateCard] = {
    # Built from the module constants rather than restating 5.50/27.50, so a rate change
    # still has exactly one home and `test_the_constants_are_used_rather_than_duplicated_
    # literals` keeps covering both pricing functions instead of only the aggregate one.
    "claude-opus-5": RateCard(INPUT_USD_PER_MTOK, OUTPUT_USD_PER_MTOK),
    # WARNING: introductory pricing with a known expiry. AWS publishes
    # 1.10x Anthropic's intro $2.00/$10.00; when the intro window closes these are expected
    # to become 3.30/16.50, a 50% rise; `test_bedrock_pricing.py` warns past the expiry.
    # Pricing here is deliberately *not* made time-dependent: a cost
    # function whose answer changes with the clock cannot be tested or reproduced, and a
    # stale rate that a verifier catches is better than a figure nobody can reproduce.
    # Within the window Sonnet 5 is *cheaper* in-region than Sonnet 4.6, which inverts
    # the usual newer-is-dearer assumption and is an artefact of the window, not a price.
    "claude-sonnet-5": RateCard(2.20, 11.00),
    "claude-sonnet-4-6": RateCard(3.30, 16.50),
    "claude-haiku-4-5": RateCard(1.10, 5.50),
    # Opus 4.6/4.7/4.8 are priced **identically** to Opus 5 in-region, all four generations
    # at 5.50/27.50 - so switching a role's model between them with `AA_MODEL_<ROLE>` is
    # cost-neutral, and pricing one as another happens to be harmless. Pinned anyway: the
    # equality is a fact about the price list, not a rule, and `config.py` will resolve
    # any of these from `ANTHROPIC_DEFAULT_OPUS_MODEL`.
    "claude-opus-4-8": RateCard(5.50, 27.50),
    "claude-opus-4-7": RateCard(5.50, 27.50),
    "claude-opus-4-6": RateCard(5.50, 27.50),
    # Exactly 2x Opus 5 on every dimension.
    "claude-fable-5": RateCard(11.00, 55.00),
    # Published under the dash spelling ("Input Tokens -
    # Standard" 11.00, "Output Tokens - Standard" 55.00, "Cache Write Tokens - Standard" 13.75,
    # "Cache Write Tokens (1h TTL) - Standard" 22.00, "Cache Read Tokens - Standard" **0.275**).
    # Input, output and both writes equal Fable 5's; the cache read is 0.025x input where every
    # other pinned model publishes 0.1x - a 4x difference on the dimension that carries most of
    # arm X's input tokens, hence the explicit override.
    "claude-fable-5-1": RateCard(11.00, 55.00, cache_read_usd_per_mtok_override=0.275),
    #: Price List API `get_products`, us-east-1, servicename "Claude Fable 5.2
    #: (Amazon Bedrock Edition)" - "Input Tokens - Standard"
    #: 8.80, "Output Tokens - Standard" 44.00, "Cache Write Tokens - Standard" 11.00 (1.25x), "(1h TTL)"
    #: 17.60 (2x), "Cache Read Tokens - Standard" **0.22** = 0.025x input, 5.1's ratio. Every dimension
    #: is 0.8x the 5.1 card.
    "claude-fable-5-2": RateCard(
        8.80, 44.00, cache_read_usd_per_mtok_override=0.22, price_list_date="2026-11-10"
    ),
    #: Price List API `get_products`, us-east-1 -
    #: 4.40 / 22.00, cache write 5.50 (1.25x), cache read **0.22** = 0.05x input.
    "claude-opus-5-5": RateCard(
        4.40, 22.00, cache_read_usd_per_mtok_override=0.22, price_list_date="2026-11-07"
    ),
}

#: The cross-region "Standard, Global" column, which a `global.`-prefixed inference profile
#: bills against - ~9% under the in-region rate. Kept as a separate table because pricing a
#: `global.` id at the in-region card silently overstates it by 10%, and this module's whole
#: argument about mixed price lists makes that exactly the wrong error to embed in the
#: pricing function. Verified against the same document: this column equals Anthropic's
#: first-party list for every model except Sonnet 5, where it equals the intro price.
BEDROCK_GLOBAL_RATES: dict[str, RateCard] = {
    "claude-opus-5": RateCard(
        BEDROCK_GLOBAL_INPUT_USD_PER_MTOK, BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK
    ),
    "claude-sonnet-5": RateCard(2.00, 10.00),
    "claude-sonnet-4-6": RateCard(3.00, 15.00),
    "claude-haiku-4-5": RateCard(1.00, 5.00),
    "claude-opus-4-8": RateCard(5.00, 25.00),
    "claude-opus-4-7": RateCard(5.00, 25.00),
    "claude-opus-4-6": RateCard(5.00, 25.00),
    "claude-fable-5": RateCard(10.00, 50.00),
    # Same document, "…- Standard, Global" column: 10.00 / 50.00, writes 12.50 / 20.00, read 0.25.
    "claude-fable-5-1": RateCard(10.00, 50.00, cache_read_usd_per_mtok_override=0.25),
    #: Same source, "…- Standard, Global" column - 8.00 / 40.00, writes 10.00 /
    #: 1h 16.00, read **0.20** = 0.025x input.
    "claude-fable-5-2": RateCard(
        8.00, 40.00, cache_read_usd_per_mtok_override=0.20, price_list_date="2026-11-10"
    ),
    #: Price List API us-east-1, "Standard, Global" - 4.00 / 20.00, writes
    #: 5.00 / 1h 8.00, read **0.20** = 0.05x input, the in-region card's ratio.
    "claude-opus-5-5": RateCard(
        4.00, 20.00, cache_read_usd_per_mtok_override=0.20, price_list_date="2026-11-07"
    ),
}

#: Not every region publishes this table, and one prices *above* us-east-1: **`us-gov-west-1`
#: bills Opus 5 at 6.00/30.00 with no Global column at all**, so a GovCloud run priced off
#: the cards above is ~9% understated; and 15 regions publish only the Global column, i.e.
#: have no in-region rate. Both are out of scope here - this
#: module prices `us-east-1`, the region `AWS_REGION` is set to for a run.
#: `test_bedrock_pricing.py --region` reports the others rather than asserting them.
BEDROCK_PRICED_REGION = "us-east-1"


#: Context-tier suffixes a model id may carry that are **pinned to price at the base model's
#: card**, mapped to nothing but themselves - a set, spelled without the brackets and lowercase,
#: because `rate_card_for` lowercases before it looks.
#:
#: `us.anthropic.claude-opus-5[1m]` is a **CLI-side alias for the 1M-context tier** and not a
#: Bedrock model id at all (`abx_harness.resolve_model` refuses one before any money is spent, because
#: every arm-X role would fail it with `ValidationException`). So the only route by which one
#: reaches this function is arm B's own `modelUsage` keys.
#:
#: **An allowlist rather than a blanket strip of any trailing `[...]`, for the reason the
#: `global.` branch below exists.** A tier suffix selects a *context window*, and a context tier
#: is the kind of thing a provider prices separately - that is what the `global.` prefix does one
#: level up, where stripping and reusing the in-region card would overstate by 10%. `1m` is in
#: here because it is free: Opus 5's 1M window is its native window on Anthropic's
#: list ($5.00/$25.00, one price, no long-context row) and Bedrock publishes no separate tier
#: either, so the base card *is* this tier's card. A future `[2m]` or `[200k]` gets None and
#: `UnknownModelRate` names it, which is the same trade the version-stamp regex takes below: a
#: refusal a human reads beats a silent mispricing nobody can see.
BASE_RATE_CONTEXT_TIERS = frozenset({"1m"})


class UnknownModelRate(LookupError):
    """No pinned rate for a model that a trial actually spent tokens on.

    Raised rather than defaulted, because the two plausible defaults are both wrong in a
    way that hides: falling back to Opus overstates a cheap model, and skipping the model
    understates the trial. A benchmark whose cost figure silently absorbs an unpriced model
    is worse than one that refuses to produce a number.
    """


#: What `rate_source_for` names when no fetched card is installed for a model: the static tables
#: above, with the date of the price list they are pinned from. The date is the
#: document's, so a reader of a journal row knows which list priced it without opening this file.
STATIC_TABLE_SOURCE = "static table (price list of 2026-09-11)"


def static_table_source(card: RateCard | None) -> str:
    """The static tables' label for one card: `STATIC_TABLE_SOURCE` with the
    card's own `price_list_date` where it carries one, else `STATIC_TABLE_SOURCE` itself (no card,
    no date).
    """
    date = getattr(card, "price_list_date", None)
    return f"static table (price list of {date})" if date else STATIC_TABLE_SOURCE


#: Rate cards installed for this process by `install_rate_cards`, keyed by
#: `canonical_model_name`'s `(name, is_global)` so an in-region card fetched for `us.…` never prices
#: a `global.` id - the mixed-list error `rate_card_for` documents, kept out of the registry too.
#: `rate_card_for` consults this before the static tables; `_INSTALLED_SOURCE` names, per key, the
#: source the card came from (the Price List API with its day, or its cache).
#: Empty unless the harness installed something.
_INSTALLED: dict[tuple[str, bool], RateCard] = {}
_INSTALLED_SOURCE: dict[tuple[str, bool], str] = {}


def canonical_model_name(model_id: str) -> tuple[str, bool]:
    """`(canonical name, is_global)` for a provider model id - the normalisation `rate_card_for`
    keys on, shared so `bedrock_pricing.SERVICE_NAMES` and the registry
    key on the very same string.

    Normalises the shapes a Bedrock id actually arrives in - a geo prefix
    (`us.`/`eu.`/`apac.`/`us-gov.`), the `anthropic.` vendor segment, a trailing context-tier suffix
    (`[1m]`, and only the tiers `BASE_RATE_CONTEXT_TIERS` pins) and a trailing version stamp
    (`-20251001-v1:0`) - so `us.anthropic.claude-opus-5[1m]` and `claude-opus-5` read the same name.
    `is_global` is the `global.` prefix: it selects the cross-region table, never the in-region one.
    """
    name = model_id.strip().lower()
    is_global = False
    if name.startswith("global."):
        name, is_global = name[len("global.") :], True
    else:
        for prefix in ("us.", "eu.", "apac.", "us-gov."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
    name = name.removeprefix("anthropic.")
    # `claude-opus-5[1m]` -> `claude-opus-5`, and **only** for a tier pinned as base-rate-priced.
    # **Trailing only**; `claude-opus-5[1m]-20251001-v1:0`
    # is therefore *not* normalised and returns None. That combination does not occur - the tier
    # suffix is a CLI alias and the dated stamp is a Bedrock id, two namespaces that never meet in
    # one string.
    # A set membership rather than a regex, because the test really is "have we priced this tier".
    if name.endswith("]"):
        head, _, tier = name[:-1].rpartition("[")
        if head and tier in BASE_RATE_CONTEXT_TIERS:
            name = head
    # `claude-haiku-4-5-20251001-v1:0` -> `claude-haiku-4-5`. Only the dated form is
    # stripped: a bare `-v2` is not a version stamp on any current model id, and treating
    # one as a stamp would price an unknown revision at the pinned card - a silent
    # mispricing, where returning None raises and gets noticed.
    name = re.sub(r"-\d{8}-v\d+(?::\d+)?$", "", name)
    return name, is_global


def install_rate_cards(cards: Mapping[str, RateCard], *, source: str) -> None:
    """Install `cards` (`{model id: RateCard}`) as this process's rates for those models, each with
    `source` as what `rate_source_for` names for it. Keys are normalised through
    `canonical_model_name`, so any spelling of the id in a journal row finds the card; a later call
    for the same model replaces the earlier. Nothing here touches the static tables."""
    for model_id, card in cards.items():
        key = canonical_model_name(model_id)
        _INSTALLED[key] = card
        _INSTALLED_SOURCE[key] = source


def clear_installed_rate_cards() -> None:
    """Forget every installed card: `rate_card_for` is back to the static tables alone."""
    _INSTALLED.clear()
    _INSTALLED_SOURCE.clear()


@contextmanager
def installed_rate_cards_scope() -> Iterator[None]:
    """A scope after which the installed cards read exactly as before it.

    Snapshots `_INSTALLED` and `_INSTALLED_SOURCE` on entry and puts both back on exit — the same
    `RateCard` objects, so an identity assertion (`rate_card_for(x) is BEDROCK_US_EAST_1_RATES[...]`)
    that held before the scope holds after it; whatever `install_rate_cards` installed inside is
    forgotten, whatever was installed before is back. A test suite wraps every test in one
    (an autouse fixture of its `conftest.py`), because the installed cards are process-global state and a
    test would otherwise read a card an earlier test installed. The product never enters this scope.
    """
    cards, sources = dict(_INSTALLED), dict(_INSTALLED_SOURCE)
    try:
        yield
    finally:
        _INSTALLED.clear()
        _INSTALLED.update(cards)
        _INSTALLED_SOURCE.clear()
        _INSTALLED_SOURCE.update(sources)


def rate_source_for(model_id: str) -> str:
    """Which list prices `model_id` in this process: the installed card's source, else
    `STATIC_TABLE_SOURCE`. Never raises and never None - a model with no card
    anywhere is still priced by nothing but the static table, which is what this says.
    A static card that carries its own `price_list_date` is named with it
    (`static_table_source`)."""
    name, is_global = canonical_model_name(model_id)
    installed = _INSTALLED_SOURCE.get((name, is_global))
    if installed is not None:
        return installed
    table = BEDROCK_GLOBAL_RATES if is_global else BEDROCK_US_EAST_1_RATES
    return static_table_source(table.get(name))


def rate_card_for(model_id: str) -> RateCard | None:
    """`RateCard` for a provider model id, or None if nothing is pinned for it.

    Normalises the shapes a Bedrock id actually arrives in - a geo prefix
    (`us.`/`eu.`/`apac.`), the `anthropic.` vendor segment, a trailing context-tier suffix
    (`[1m]`, and only the tiers `BASE_RATE_CONTEXT_TIERS` pins) and a trailing version stamp
    (`-20251001-v1:0`) - so `us.anthropic.claude-opus-5[1m]` and `claude-opus-5` resolve to the
    same card. Returning None rather than raising keeps this usable for a log line that
    must not crash a paid run. The normalisation is `canonical_model_name`,
    and a card the harness installed for the run (`install_rate_cards`) is returned before the
    static tables are consulted - by the same key, so a `global.` id never gets an in-region card.

    **A `global.` prefix selects the cross-region table, not the in-region one.** Stripping
    it and pricing at the in-region card would overstate by 10% - the same mixed-list error
    this module exists to document, embedded in the function that is supposed to prevent it.
    """
    name, is_global = canonical_model_name(model_id)
    installed = _INSTALLED.get((name, is_global))
    if installed is not None:
        return installed
    table = BEDROCK_GLOBAL_RATES if is_global else BEDROCK_US_EAST_1_RATES
    return table.get(name)


def _usd_at_card(
    card: RateCard,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
    cache_write_multiplier: float | None,
) -> float:
    """Four counters at one card, **unrounded** USD - the one arithmetic `per_model_cost_usd` and
    `aggregate_cost_usd` share. Each dimension at its own published rate; the
    write at the card's 5-minute rate, or at the card's **own** input rate scaled by
    ``cache_write_multiplier`` when one is given (`CACHE_WRITE_1H_MULTIPLIER` for a 1-hour TTL)."""
    if cache_write_multiplier is None:
        write_usd = card.cache_write_5m_usd_per_mtok
    else:
        write_usd = card.input_usd_per_mtok * cache_write_multiplier
    return (
        card.input_usd_per_mtok * input_tokens
        + card.cache_read_usd_per_mtok * cache_read_tokens
        + write_usd * cache_creation_tokens
        + card.output_usd_per_mtok * output_tokens
    ) / 1_000_000


def per_model_cost_usd(usage: Usage, cache_write_multiplier: float | None = None) -> float:
    """Bedrock cost of ``usage``, pricing **each model at its own rates**.

    Prefer this to `modelled_cost_usd` whenever `usage.models` is populated: the aggregate
    function applies Opus rates to every token, which is correct only while a trial used
    Opus alone. For a trial that used exactly one model, and that model Opus 5, the two agree
    exactly.

    Raises `UnknownModelRate` if any model has no pinned card. Requires
    ``usage.models``; with an empty list there is nothing to price per model and the
    caller wants `modelled_cost_usd` instead, so that is a `ValueError` rather than a
    silent zero.
    """
    if not usage.models:
        raise ValueError(
            "usage.models is empty - nothing was measured per model. Use "
            "modelled_cost_usd(usage) for the aggregate, which prices every token at "
            "Opus 5 rates and says so."
        )
    total = 0.0
    for model in usage.models:
        card = rate_card_for(model.model_id) or rate_card_for(model.canonical_model)
        if card is None:
            raise UnknownModelRate(
                f"no pinned Bedrock rate for {model.model_id!r} "
                f"(canonical {model.canonical_model!r}); it spent "
                f"{model.input_tokens + model.output_tokens:,} tokens. Add it to "
                f"BEDROCK_US_EAST_1_RATES from the published price list rather than "
                f"letting it be priced as Opus."
            )
        total += _usd_at_card(
            card,
            input_tokens=model.input_tokens,
            output_tokens=model.output_tokens,
            cache_read_tokens=model.cache_read_tokens,
            cache_creation_tokens=model.cache_creation_tokens,
            cache_write_multiplier=cache_write_multiplier,
        )
    return round(total, 4)


def aggregate_cost_usd(
    usage: Usage, model_id: str, cache_write_multiplier: float | None = None
) -> float:
    """Bedrock cost of ``usage``'s **four flat counters at one named model's card**.

    `modelled_cost_usd` prices the aggregate at Opus 5's constants whatever model ran, and says so;
    this prices it at `rate_card_for(model_id)` - the card the harness installed for the run when it
    installed one, the static table's otherwise, the Global column for a `global.` id - and raises
    `UnknownModelRate` when no card exists, for the reason `per_model_cost_usd` does: a model with no
    card must not be priced as another. The `usage.models` breakdown is **not** consulted - the
    caller wanting per-model arithmetic has `per_model_cost_usd`; this is for a record that names no
    model of its own and whose caller knows which model ran.

    Written for `TOKEN_SOURCE_STREAM_ACCUMULATION` - an agent arm's timed-out or crashed partial
    stream, which `run_agent_arm` salvages and which carries no `modelUsage`, so it must be priced
    at the card of the model that ran rather than at Opus 5's. Whichever card, the figure over that
    source is an **estimate** and `abx_harness.record_bedrock_cost` journals it as one.

    ``cache_write_multiplier`` scales the card's own input rate, as it does in `per_model_cost_usd`;
    None is the published 5-minute write.
    """
    card = rate_card_for(model_id)
    if card is None:
        name, _ = canonical_model_name(model_id)
        raise UnknownModelRate(
            f"no pinned Bedrock rate for {model_id!r} (canonical {name!r}); its "
            f"{usage.billed_tokens:,} billed tokens cannot be priced at another model's card. Add it "
            f"to BEDROCK_US_EAST_1_RATES from the published price list."
        )
    return round(
        _usd_at_card(
            card,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            cache_write_multiplier=cache_write_multiplier,
        ),
        4,
    )


#: Graph node id -> the role whose model it invokes. Only the model-invoking nodes are here.
#: The graph's other five nodes - `req_gate`, `design_gate`, `task_gate`, `run_report` and
#: `escalate` - are deterministic code and spend nothing, so a node of theirs carrying usage
#: would be a bug rather than a cost.
#:
#: The node id *is* the role id for the first four, so the mapping is close to an identity; it is
#: kept because `usage_by_role` must reject any node id that is *not* a role - a deterministic gate
#: reporting tokens has to stay visible as an anomaly rather than be silently attributed.
NODE_TO_ROLE = {
    "business": "business",
    "architect_design": "architect_design",
    "developer": "developer",
    "executer": "executer",
    # The Developer's integration pass: node `integration`, label `developer[integration]`;
    # `executer` maps a `GraphResult` that carries that node id.
    "integration": INTEGRATION_LABEL,
}


#: The harvest's spellings of the four counters, Strands' (`activity.usage_by_role`) on the left.
_HARVEST_SPELLINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("input_tokens", ("inputTokens", "input_tokens")),
    ("output_tokens", ("outputTokens", "output_tokens")),
    ("cache_read_tokens", ("cacheReadInputTokens", "cache_read_tokens")),
    (
        "cache_creation_tokens",
        ("cacheWriteInputTokens", "cacheCreationInputTokens", "cache_creation_tokens"),
    ),
)
#: The test preflight's label (`nodes/test_preflight.TEST_PREFLIGHT_LABEL`), spelled here so this module
#: imports no node: the harvest's key for the spend folded into the integration node's figure.
_TEST_PREFLIGHT_LABEL = "developer[test_preflight]"


#: The per-role usage's row for every researcher Agent of the run.
RESEARCHERS_ROW = "researchers"
#: A researcher's recorder label: `<role>[research-<job>.<attempt>]` (`grounding.research.research_label`).
_RESEARCHER_LABEL = re.compile(r"\[research-\d+\.\d+\]$")


def harvest_rows(harvest: Any) -> dict[str, dict[str, int]]:
    """The ledger's per-label harvest folded into the per-role rows' names.

    A researcher label (`<role>[research-j.a]`) lands in `RESEARCHERS_ROW`; the integration pass and
    the test preflight keep their own labels, as `usage_by_role` names them; every other label folds
    into its `role_family` (a fan-out child, an authoring segment). Counters are summed in this
    module's names. The harvest exceeds the `GraphResult` by exactly the
    researchers' tokens, so these rows are what the two records
    are compared on. Never raises; a non-mapping reads `{}`.
    """
    rows: dict[str, dict[str, int]] = {}
    if not isinstance(harvest, Mapping):
        return rows
    for label, raw in harvest.items():
        if not isinstance(raw, Mapping):
            continue
        name = str(label)
        if _RESEARCHER_LABEL.search(name):
            row = RESEARCHERS_ROW
        elif name in (INTEGRATION_LABEL, _TEST_PREFLIGHT_LABEL):
            row = name
        else:
            row = role_family(name)
        try:
            counts = _harvest_counts(raw)
        except TypeError, ValueError:
            continue
        into = rows.setdefault(row, dict.fromkeys(counts, 0))
        for key, value in counts.items():
            into[key] += value
    return rows


def _harvest_counts(raw: Mapping[str, Any]) -> dict[str, int]:
    """One harvest entry in this module's names; the first spelling present wins, absent is 0."""
    out: dict[str, int] = {}
    for name, spellings in _HARVEST_SPELLINGS:
        out[name] = 0
        for spelling in spellings:
            if spelling in raw:
                out[name] = int(raw.get(spelling) or 0)
                break
    return out


def usage_by_role(
    result: Any, harvest: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, dict[str, int]]:
    """`{role: {token counts}}` from a Strands ``GraphResult``'s per-node results.

    The build stage is the Developer's integration pass, node
    `integration`, attributed to `developer[integration]` (`NODE_TO_ROLE`). Its node figure carries the
    test preflight's spend too;
    when ``harvest`` - the ledger's `usage_by_role`, keyed by label - records `developer[test_preflight]`,
    that figure is split back out under its own key and subtracted from the integration pass's (floored at
    0), so the three Developer assignments are three keys here and `role_family` still folds them for
    pricing. Without a harvest, or without the preflight in it, the node figure is reported whole.

    **Not** ``autonomous_agent.activity.usage_by_role``, which is spelled identically and asks the
    same question of a different instrument: that one reads the figures the recorder harvested into
    the *ledger* as each model call completed, so it survives a trial that raised; this one needs a
    ``GraphResult``, which a raising trial never produces. They differ in
    spelling too - this returns this module's snake_case names, that one Strands' ``inputTokens`` -
    so ``usage_from_role_harvest`` canonicalises on the way in. This module is imported at file
    scope and the product's is imported under an alias where it is used, so the two never
    collide in practice.

    This is the axis the benchmark cares about - *which role burns the tokens*.

    Read from ``result.results`` rather than from the role Agents, which needs no change to
    the pipeline, and rather than from ``accumulated_usage``, which cannot express it. Two
    properties make it correct, and they are the same fact from both ends:

    * ``state.results[node_id]`` holds only the **last** execution of a revisited node, and
    * an Agent's ``EventLoopMetrics`` is cumulative for the Agent's lifetime and never reset
      (a second call reports the running total, not that call's own usage).

    So for a node run three times the surviving entry is that role's total, which is what we
    want. The graph-level figures have the opposite behaviour - ``_accumulate_metrics`` *adds*
    each execution's cumulative value, so three executions contribute U1 + (U1+U2) +
    (U1+U2+U3). **Per-role sums are therefore the more correct total**, and where they
    disagree with the flat counters the flat ones are the inflated pair. Both spellings of the
    cache-write key are accepted, for the reasons in ``usage_from_graph_result``.
    """
    out: dict[str, dict[str, int]] = {}
    node_results = getattr(result, "results", None)
    if not isinstance(node_results, dict):
        return out
    for node_id, node_result in node_results.items():
        role = NODE_TO_ROLE.get(str(node_id))
        if role is None:
            continue
        raw = getattr(node_result, "accumulated_usage", None)
        if not isinstance(raw, dict):
            continue
        write = 0
        for key in ("cacheWriteInputTokens", "cacheCreationInputTokens"):
            if key in raw:
                write = int(raw.get(key) or 0)
                break
        counts = {
            "input_tokens": int(raw.get("inputTokens") or 0),
            "output_tokens": int(raw.get("outputTokens") or 0),
            "cache_read_tokens": int(raw.get("cacheReadInputTokens") or 0),
            "cache_creation_tokens": write,
        }
        # Summed rather than assigned: two node ids may map to one role,
        # and silently keeping the last would understate it.
        into = out.setdefault(role, dict.fromkeys(counts, 0))
        for key, value in counts.items():
            into[key] += value
    preflight = harvest.get(_TEST_PREFLIGHT_LABEL) if isinstance(harvest, Mapping) else None
    if INTEGRATION_LABEL in out and isinstance(preflight, Mapping):
        split = _harvest_counts(preflight)
        integration = out[INTEGRATION_LABEL]
        for key, value in split.items():
            integration[key] = max(0, integration.get(key, 0) - value)
        out[_TEST_PREFLIGHT_LABEL] = split
    # The researcher Agents report to the ledger and never to the graph, so their
    # row comes from the harvest; with it the rows add up to the record a harvest-priced row is priced over.
    researchers = harvest_rows(harvest).get(RESEARCHERS_ROW) if out else None
    if researchers is not None:
        out[RESEARCHERS_ROW] = researchers
    return out


def attribute_to_configured_model(usage: Usage, models_by_role: dict[str, str]) -> None:
    """Assign arm X's aggregate tokens to the model its roles were configured with.

    In place, and only when it is sound. Strands stores no model id on any result or metrics
    object, so configuration is the only source - see `ModelUsage.attributed`. Two cases:

    * **one distinct model across all roles** (the default: every role resolves through the
      same ``[models]`` table) - the aggregate is unambiguously that model's, so it becomes a
      single attributed `ModelUsage` and the trial prices per-model exactly;
    * **more than one, with ``usage.by_role`` captured** - each role's measured tokens go to
      its own configured model's rate card, and models shared by several roles are summed. A
      mixed-tier config is priceable exactly, which is the whole reason per-role capture is
      worth having: with Sonnet 5 at 0.733x its list price rather than 1.10x, charging a whole
      aggregate at one model's rate is wrong by a large and unpredictably signed margin.
    * **more than one, with no per-role capture** - the models are known but the split is not,
      so *no* honest per-model figure exists. `models` is deliberately left empty and only
      `models_configured` is recorded, so the caller says "split not captured" rather than
      producing a number that looks per-model and is not.

    Recording ``models_configured`` in every case is the point: the run says what it ran on,
    so a later report never has to re-read a config file that may since have changed.
    """
    usage.models_configured = sorted(set(models_by_role.values()))
    if not usage.models_configured:
        return

    def _record(model_id: str, counts: dict[str, int]) -> ModelUsage:
        return ModelUsage(
            model_id=model_id,
            # Not read from the provider - inferred from the fact that `roles/factory.py`
            # builds a `BedrockModel` for every role. Correct while that is the only client.
            provider="bedrock",
            canonical_model=model_id.rsplit(".", 1)[-1],
            input_tokens=counts["input_tokens"],
            output_tokens=counts["output_tokens"],
            cache_read_tokens=counts["cache_read_tokens"],
            cache_creation_tokens=counts["cache_creation_tokens"],
            # No `reported_cost_usd`: arm X has no provider cost figure, and inventing one
            # here is precisely what `Metrics.cost_usd` stays None to prevent.
            attributed=True,
        )

    if len(usage.models_configured) == 1:
        # One model, so the aggregate is unambiguously its - and the flat counters are used in
        # preference to the per-role sums.
        usage.models = [
            _record(
                usage.models_configured[0],
                {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "cache_read_tokens": usage.cache_read_tokens,
                    "cache_creation_tokens": usage.cache_creation_tokens,
                },
            )
        ]
        return

    if not usage.by_role:
        return

    # Mixed config with per-role measurement: group roles by the model they were configured
    # with. A role present in `by_role` but absent from `models_by_role` is dropped
    # deliberately - pricing tokens against a model nobody recorded would be a guess, and
    # `models` being empty makes the caller say so.
    #
    # **The lookup falls back to the role *family*.**
    # A fan-out child records its usage under `config.role_label(role, slice)` -
    # `developer[S1]` - while `models_by_role` comes from `Settings.models` and is keyed on the bare
    # role, so an exact-match lookup alone would find nothing and drop the entry: on a
    # mixed-tier config, every one of the Developer's tokens missing from the priced view.
    # The exact key is tried first, so a deployment that configures a model per slice keeps that
    # precision; the family is the fallback, not the lookup.
    grouped: dict[str, dict[str, int]] = {}
    for role, counts in usage.by_role.items():
        # Presence, not truthiness: "configured, to an id this harness cannot read" and "not configured"
        # are different findings, and an `or` here would quietly reprice the first as the second.
        model_id = (
            models_by_role[role]
            if role in models_by_role
            else models_by_role.get(role_family(role))
        )
        if model_id is None:
            continue
        into = grouped.setdefault(
            model_id,
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
            },
        )
        for key in into:
            into[key] += int(counts.get(key) or 0)
    usage.models = [_record(model_id, counts) for model_id, counts in sorted(grouped.items())]


#: The four counters `usage_with_counters` replaces - the same four the harness's usage audit compares.
_REPLACED_COUNTERS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")


def usage_with_counters(usage: Usage, counters: Mapping[str, int], *, token_source: str) -> Usage:
    """`usage` with its four token counters replaced by `counters`, as a new `Usage`.
    Pure: `usage` is never touched.

    Built for one reader: `abx_harness.pricing_usage`, which prices arm X over the ledger harvest when
    the harvest covers at least what the `GraphResult` did - the researcher Agents
    report to the ledger and never to the graph. The graph's **shape** is kept (`models_configured`,
    `by_role`, `partial`, `unaccounted_invocations`, `cache_unmeasured`) and the harvest's **numbers**
    are taken, so the per-model pricer prices the result on the same card it priced the graph on. The
    single attributed `ModelUsage` carries the same four counters, with no `reported_cost_usd` (a
    provider figure over other numbers would be a claim nobody made); a usage naming no model gets
    none. A missing counter reads zero. **`ValueError` when `usage.models` names more than one model**:
    the graph's split between them cannot be carried onto numbers counted elsewhere, and a guess at
    it is exactly the mispricing `attribute_to_configured_model` refuses to make.
    """
    distinct = list(dict.fromkeys(m.model_id for m in usage.models))
    if len(distinct) > 1:
        raise ValueError(
            f"usage names more than one model ({', '.join(distinct)}): its split between them "
            "cannot be carried onto counters counted by another instrument"
        )
    uncached, output, read, written = (int(counters.get(name) or 0) for name in _REPLACED_COUNTERS)
    models = [
        replace(
            usage.models[0],
            reported_cost_usd=None,
            input_tokens=uncached,
            output_tokens=output,
            cache_read_tokens=read,
            cache_creation_tokens=written,
        )
        for _ in usage.models[:1]
    ]
    return replace(
        usage,
        models=models,
        models_configured=list(usage.models_configured),
        by_role={role: dict(split) for role, split in usage.by_role.items()},
        token_source=token_source,
        input_tokens=uncached,
        output_tokens=output,
        cache_read_tokens=read,
        cache_creation_tokens=written,
    )


def first_party_cost_usd(usage: Usage) -> float:
    """``usage`` priced on Anthropic's first-party list instead of Bedrock's.

    Exists for one reason: the agent CLI reports `total_cost_usd` computed on this
    list even when `CLAUDE_CODE_USE_BEDROCK=1` sends the traffic to Bedrock (the routing is
    the operator's choice). Arm B's
    recorded cost is that number, so it understates what the arm would cost on the
    list it actually ran against by exactly `BEDROCK_IN_REGION_PREMIUM`.

    Keeping both functions is what stops the two lists being *mixed*: dividing a
    Bedrock-priced arm X by a first-party-priced arm B inflates the ratio by the premium,
    where both arms on either list give the same ratio.
    """
    return round(
        (
            ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK * usage.input_tokens
            + ANTHROPIC_FIRST_PARTY_CACHE_READ_USD_PER_MTOK * usage.cache_read_tokens
            + ANTHROPIC_FIRST_PARTY_CACHE_WRITE_5M_USD_PER_MTOK * usage.cache_creation_tokens
            + ANTHROPIC_FIRST_PARTY_OUTPUT_USD_PER_MTOK * usage.output_tokens
        )
        / 1_000_000,
        4,
    )


def modelled_cost_usd(usage: Usage, cache_write_multiplier: float | None = None) -> float:
    """Bedrock ``us-east-1`` list-price cost of ``usage``, cache priced separately.

    A *model* for either arm - the caller is responsible for saying so beside every
    figure it produces. It is correct for arm B too, and preferable to arm B's
    recorded `cost_usd` when both arms run on Bedrock, because the CLI's figure is computed
    on Anthropic's first-party list.
    Neither number is an invoice; see `first_party_cost_usd`.

    The column follows how AWS meters the traffic: a
    `us.anthropic.claude-opus-5` call is metered as
    `USE1-anthropic.claude-opus-5-...-input-tokens-standard` - the in-region
    "Standard" dimension, with no `-global` suffix. So the `us.`
    geo profile bills in-region, not "Standard, Global".

    ``cache_write_multiplier`` defaults to the 5-minute TTL, which is what
    ``cache_control: {"type": "ephemeral"}`` gets without an explicit ``ttl``.
    Pass ``CACHE_WRITE_1H_MULTIPLIER`` for a 1-hour-TTL run - ``Usage`` cannot
    tell the two apart, because neither Bedrock's ``cacheCreationInputTokens``
    nor Strands' accumulated usage splits cache creation by TTL. If a run mixes
    TTLs, this model cannot price it and the run has to say which it assumed.

    With no cache activity every multiplier applies to a zero, so this is
    arithmetically identical to a flat input-and-output model.
    """
    # Each component is priced with its **own published per-MTok rate** rather than
    # input x multiplier. AWS publishes four independent dimensions, so multiplying
    # would re-derive a number the source already states, and would silently drift if
    # AWS ever changed one dimension without the others. The multipliers serve as a
    # consistency check, not as the arithmetic.
    if cache_write_multiplier is None:
        cache_write_usd = CACHE_WRITE_5M_USD_PER_MTOK
    else:
        cache_write_usd = INPUT_USD_PER_MTOK * cache_write_multiplier
    input_usd = (
        INPUT_USD_PER_MTOK * usage.input_tokens
        + CACHE_READ_USD_PER_MTOK * usage.cache_read_tokens
        + cache_write_usd * usage.cache_creation_tokens
    )
    output_usd = OUTPUT_USD_PER_MTOK * usage.output_tokens
    # 4dp to match the rounding arm B's provider figure is stored with, so the
    # two are compared at the same precision.
    return round((input_usd + output_usd) / 1_000_000, 4)


@dataclass
class Metrics:
    """Everything measured about one trial, arm-agnostic where possible."""

    wall_clock_s: float = 0.0
    usage: Usage = field(default_factory=Usage)

    #: Provider-computed, arm B only. None for arm X, which has no equivalent -
    #: writing a token-derived estimate here would put a modelled number in the
    #: same field as a billed one. Arm X's modelled figure is obtained by calling
    #: `modelled_cost_usd(metrics.usage)`, which is a free function precisely so
    #: that there is no code path by which it lands in this field.
    cost_usd: float | None = None

    # Behaviour. Attempts and completions are counted separately for every
    # capability an arm is granted: attempts that the permission layer refused every time
    # would read, on a single counter, as "did not try".
    tool_calls: int = 0
    #: **`None` means "not recorded"**, and is not a measured zero. The terminal
    #: `result` event is the agent arms' only source for this counter (see `parse_stream`), so
    #: a truncated stream has no figure at all — the same reason `cost_usd` above is None
    #: rather than $0. Arm X assigns it from the live activity counters on every path.
    denied_tool_calls: int | None = None
    #: Every `is_error` tool result of an agent arm, by cause: `read_block` (the
    #: CLI's `blockReadsOutsideWorkingDirectories` refusing a command for its shape), `approval` (its
    #: multi-operation Bash policy), `tool_failure` (a command that ran and exited non-zero, `Exit code N`)
    #: and `other`. `denied_tool_calls` above is the CLI's own `permission_denials` count and equals
    #: `read_block + approval`; the failures are not denials. **`None` means "not recorded"**: a journal
    #: without the field, a stream with no tool result, or arm X, which has no agent-CLI stream.
    denial_causes: dict[str, int] | None = None
    mcp_calls_executed: int = 0
    mcp_calls_failed: int = 0
    #: How many `mcp__lorekeeper__*` tools the stream's init event advertised — the
    #: arbiter for the grounded arm's ambiguous zero: 0 executed calls beside N > 0 advertised
    #: is an arm that ignored the server; beside 0 advertised, a server that never connected.
    #: **`None` means "not recorded"**: a journal without the field, a stream with no init
    #: event, or arm X, which has no agent-CLI stream. Never defaulted to 0 — an unmeasured
    #: advertisement must not read as "never connected".
    mcp_tools_advertised: int | None = None
    turns: int = 0

    # Estate behaviour, multirepo layout only. Counted from the filesystem rather
    # than the transcript: a refused clone still leaves a `git clone` in the stream, so
    # attempts and completions have to be separate numbers or a silently-denied
    # capability reads as one that was never used.
    repos_cloned: int = 0
    cloned_repo_names: list[str] = field(default_factory=list)

    # Arm X structure. Zero/empty for arm B, which has no roles.
    #
    #: How many times the Developer node executed. **0 or 1 by graph shape** - the graph is
    #: acyclic and each role runs once - so this is the check that the shape held:
    #: 0 means the run halted before the Developer, and anything above 1 means
    #: a node was revisited and the flat graph-level token counters are double-counting (see
    #: `usage_from_graph_result`). Read from `node_order`, not from a wrapper around the role.
    developer_invocations: int = 0
    #: Stories in `design.md`, from `ledger["story_ids"]`: a description of
    #: the design's size.
    stories_planned: int = 0
    #: Tasks in `tasks.md`, from `ledger["task_ids"]`. The Developer's deliverable in every run,
    #: implementing or not, which is why it is the one arm-X size metric that is never absent.
    tasks_planned: int = 0
    #: Did arm X write code, or only plan it? `ledger["implement_code"]`, i.e. what the run
    #: itself recorded. **`None` means "not applicable or not recorded"**: arm B has no such
    #: switch (it always implements), and a journal without this field cannot
    #: say. `False` is load-bearing - a plan-only arm X has no diff, so scoring it against arm
    #: B compares a plan with an implementation. `abx_harness.summarise` refuses to aggregate it.
    implement_code: bool | None = None
    #: Did arm X run one Developer Agent, or one per user story? `Settings.fan_out_developers`, i.e.
    #: what the harness *configured* - deliberately not read back from the ledger, because the
    #: product does not record the setting: `ledger["developer_fan_out"]` appears only when a fan-out
    #: actually happens, so its absence cannot tell "off" from "on and lost before it recorded".
    #: **`None` means "not applicable or not recorded"** on the same three-valued discipline as
    #: `implement_code`: arm B has no such switch (the CLI reads no `AA_*` variable), and a journal
    #: without this field cannot say.
    #: Recorded per trial for the reason `Trial.layout` and `Trial.sandbox` are: it changes what a
    #: number means. It is also the only in-journal record of which arm of a fan-out generation a row
    #: belongs to - `already` is keyed on `(arm, trial)` and on nothing about the configuration.
    fan_out_developers: bool | None = None
    #: The delivery figures of an implementing arm X: how many of the design's stories
    #: the Developer's own ticks say it built in full, in part, or not at all, and how many tasks it
    #: ticked. From `ledger["delivery_account"]` on a run that wrote one, and from `story_ids` x
    #: `done` in the run's `tasks.json` on a run without it - see
    #: `abx_harness.delivery_completion`, which is the one place they are computed. **`None` means
    #: "not recorded"** on the same three-valued discipline as `implement_code`: arms A and B have no
    #: plan to count against, a journal without the fields cannot say, and an arm X
    #: whose plan the harness could not read must not read as "built nothing". `tasks_planned` is
    #: the total the `tasks_done` figure is read against. Reported, never verified: a ticked task is
    #: the Developer's self-report, and these are that report counted.
    stories_built: int | None = None
    stories_partial: int | None = None
    stories_not_built: int | None = None
    tasks_done: int | None = None
    #: `{authoring role: "lorekeeper" | "steering-file" | "unrecorded"}` - where each role's
    #: document guidance came from, joined from the `node: "guidance"` trace events. A role
    #: absent from the mapping never reached its gate, which is different from having no
    #: guidance, so absence is not filled in with a default.
    guidance_by_role: dict[str, str] = field(default_factory=dict)
    node_order: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "wall_clock_s": round(self.wall_clock_s, 1),
            "cost_usd": self.cost_usd,
            "usage": self.usage.as_dict(),
            "tool_calls": self.tool_calls,
            "denied_tool_calls": self.denied_tool_calls,
            "denial_causes": self.denial_causes,
            "mcp_calls_executed": self.mcp_calls_executed,
            "mcp_calls_failed": self.mcp_calls_failed,
            "mcp_tools_advertised": self.mcp_tools_advertised,
            "turns": self.turns,
            "repos_cloned": self.repos_cloned,
            "cloned_repo_names": self.cloned_repo_names,
            "developer_invocations": self.developer_invocations,
            "stories_planned": self.stories_planned,
            "tasks_planned": self.tasks_planned,
            "implement_code": self.implement_code,
            "fan_out_developers": self.fan_out_developers,
            "stories_built": self.stories_built,
            "stories_partial": self.stories_partial,
            "stories_not_built": self.stories_not_built,
            "tasks_done": self.tasks_done,
            "guidance_by_role": self.guidance_by_role,
            "node_order": self.node_order,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Metrics:
        u = payload.get("usage") or {}
        usage = Usage(
            # `or 0`, not just a default: an explicit `"input_tokens": null` on disk returns
            # None from `.get(k, 0)`, and a None token count propagates into every derived
            # property and every price.
            input_tokens=u.get("input_tokens") or 0,
            output_tokens=u.get("output_tokens") or 0,
            cache_read_tokens=u.get("cache_read_tokens") or 0,
            cache_creation_tokens=u.get("cache_creation_tokens") or 0,
            partial=u.get("partial", False),
            unaccounted_invocations=u.get("unaccounted_invocations", 0),
            cache_unmeasured=u.get("cache_unmeasured", False),
            output_estimated=(
                u["output_estimated"] if isinstance(u.get("output_estimated"), bool) else None
            ),
            # An absent key, a null and a non-string all land on "unrecorded" rather than on
            # anything that would read as a claim about which instrument was used.
            token_source=(
                u["token_source"]
                if isinstance(u.get("token_source"), str)
                else TOKEN_SOURCE_UNRECORDED
            ),
            # Absent in a row without this field, hence the `or []`.
            models=[
                ModelUsage.from_dict(x) for x in (u.get("models") or []) if isinstance(x, dict)
            ],
            models_configured=[str(x) for x in (u.get("models_configured") or [])],
            by_role={
                str(role): {str(k): int(v or 0) for k, v in (counts or {}).items()}
                for role, counts in (u.get("by_role") or {}).items()
                if isinstance(counts, dict)
            },
        )
        return cls(
            wall_clock_s=payload.get("wall_clock_s", 0.0),
            usage=usage,
            cost_usd=payload.get("cost_usd"),
            tool_calls=payload.get("tool_calls", 0),
            # `.get` with no default, deliberately: a payload without the key cannot say, which
            # is exactly `None` and not the same claim as a measured zero — the `implement_code`
            # rule: a record without the key must under-claim rather than invent.
            denied_tool_calls=payload.get("denied_tool_calls"),
            # `.get` with no default: absent is "cannot say", never zeros.
            denial_causes=_denial_causes(payload.get("denial_causes")),
            mcp_calls_executed=payload.get("mcp_calls_executed", 0),
            mcp_calls_failed=payload.get("mcp_calls_failed", 0),
            # `.get` with no default: absent means the journal cannot say, which is `None` and
            # not a measured zero - the `implement_code` rule, and load-bearing here because a
            # zero *is* one of this field's two verdicts.
            mcp_tools_advertised=payload.get("mcp_tools_advertised"),
            turns=payload.get("turns", 0),
            repos_cloned=payload.get("repos_cloned", 0),
            cloned_repo_names=payload.get("cloned_repo_names") or [],
            developer_invocations=payload.get("developer_invocations", 0),
            stories_planned=payload.get("stories_planned", 0),
            tasks_planned=payload.get("tasks_planned", 0),
            # `.get` with no default, deliberately: absent means "this journal does not carry the
            # field", which is exactly `None`, and is not the same claim as `False`.
            implement_code=payload.get("implement_code"),
            # `.get` with no default for the same reason as the line above.
            fan_out_developers=payload.get("fan_out_developers"),
            # `.get` with no default, all four:
            # an absent figure is `None`, never a measured 0 - the `implement_code` rule again,
            # load-bearing here because 0 stories built *is* one of the readings.
            stories_built=payload.get("stories_built"),
            stories_partial=payload.get("stories_partial"),
            stories_not_built=payload.get("stories_not_built"),
            tasks_done=payload.get("tasks_done"),
            guidance_by_role={
                str(role): str(source)
                for role, source in (payload.get("guidance_by_role") or {}).items()
            },
            node_order=payload.get("node_order") or [],
            # A `review_iterations` key in a journal row is ignored rather than rejected, so a
            # row that carries it loads.
        )


def token_log_line(task_id: str, arm: str, trial: int, metrics: Metrics) -> str:
    """One operator-facing line accounting for a trial's tokens and both cost figures.

    Makes the arithmetic visible while the run is still going: a trial that recorded
    implausible usage - a tenth of the input tokens, say, or a zero cache count from an
    instrument that cannot measure cache - is otherwise seen only when `trials.jsonl` is read.

    **Never raises**, and the guarantee is structural rather than aspirational: the whole
    body is wrapped, because the inputs come off disk via `Metrics.from_dict`, which does no
    type coercion beyond a default - a journal row with `"input_tokens": null` or a
    `cost_usd` that is a string reaches here as-is. It is called after the journal is
    written, on a trial that has already been paid for, so neither a formatting fault nor an
    unpriceable model may be allowed to abort the loop and lose the *remaining* trials of a
    paid run. An unpriceable model degrades to `unpriced` with the reason attached, rather
    than to a number that looks fine.
    """
    try:
        return _token_log_line(task_id, arm, trial, metrics)
    except Exception as exc:  # noqa: BLE001 - see the docstring; losing trials is worse
        return f"[{task_id}] arm {arm} trial {trial}: accounting unavailable ({exc!r})"


def _token_log_line(task_id: str, arm: str, trial: int, metrics: Metrics) -> str:
    u = metrics.usage
    parts = [
        f"[{task_id}] arm {arm} trial {trial}:",
        f"{u.total_input_tokens:,} in",
        f"({u.input_tokens:,} uncached + {u.cache_read_tokens:,} cache-read"
        f" + {u.cache_creation_tokens:,} cache-write"
        + (", cache UNMEASURED" if u.cache_unmeasured else "")
        + ")",
        f"/ {u.output_tokens:,} out;",
    ]

    if u.models:
        parts.append(
            " + ".join(
                f"{m.provider or 'provider?'} {m.model_id or m.canonical_model or 'model?'}"
                # An attributed record must never read like an observed one. Arm B's provider
                # names the model; arm X's comes from configuration, and the reader has to be
                # able to tell which without opening the journal.
                + (" (from config)" if m.attributed else "")
                for m in u.models
            )
            + ";"
        )
    elif len(u.models_configured) > 1:
        # Known models, uncaptured split. Named rather than smoothed over: this is the one
        # case where no honest per-model figure exists, and the aggregate below is priced at
        # Opus 5 rates whatever the config said.
        parts.append(f"MIXED config {','.join(u.models_configured)}, split not captured;")
    else:
        parts.append("model unmeasured;")

    # `isinstance`, not `is not None`: a journal row can carry a string here and `:.4f`
    # would raise on it.
    reported = f"${metrics.cost_usd:.4f}" if isinstance(metrics.cost_usd, (int, float)) else "n/a"
    parts.append(f"reported {reported},")

    # The comparable figure: same price list for every arm. Per-model when the breakdown
    # exists, aggregate-at-Opus-rates otherwise, and always labelled which - a reader must
    # never have to guess whether a cheaper model was priced as Opus.
    try:
        if u.models:
            parts.append(f"bedrock ${per_model_cost_usd(u):.4f} (per-model)")
        elif len(u.models_configured) > 1:
            parts.append(
                f"bedrock ${modelled_cost_usd(u):.4f} (aggregate at Opus 5 rates - UNSOUND "
                f"for this mixed config)"
            )
        else:
            parts.append(f"bedrock ${modelled_cost_usd(u):.4f} (aggregate at Opus 5 rates)")
    except Exception as exc:  # noqa: BLE001 - a bad token count must not cost a trial
        parts.append(f"bedrock unpriced ({type(exc).__name__}: {exc})")

    if u.partial:
        # The count is only meaningful for arm X, which knows how many invocations it lost.
        # Arm B's partial cases (a result event with no `modelUsage`, and a stream with no result
        # event) have no such number, and "0 invocation(s) unaccounted" beside a PARTIAL flag
        # reads as a contradiction.
        #
        # **"A floor" is a claim, not a synonym for PARTIAL, and it is false for one source.**
        # `stream_accumulation` is not an aggregate - a reader who is told "floor" will correct the
        # figure upwards, which may be the wrong direction. The other two partial sources are floors
        # and keep the word: `role_harvest` is every completed call, `unmeasured` is nothing.
        if u.unaccounted_invocations:
            floor = f"[PARTIAL: {u.unaccounted_invocations} invocation(s) unaccounted"
        elif u.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION:
            floor = "[PARTIAL: totals are not an aggregate"
        else:
            floor = "[PARTIAL: totals are a floor"
        # ...and *which* floor, because there are two and they differ by everything:
        # `role_harvest` is every completed model call, `unmeasured` is nothing at all. The
        # operator reading this line during a paid run is the reader who most needs to know
        # whether the crash cost him the numbers or only the artifacts.
        parts.append(floor + (f", source {u.token_source}]" if u.token_source else "]"))
    # Said on the operator-facing line as well as in the summary, because it invalidates the
    # comparison rather than merely qualifying it: a plan-only arm X wrote three documents and
    # no code, so its diff-based score is 0 for a reason that is not orchestration. `run_arm_x`
    # forces `AA_IMPLEMENT_CODE` on, so seeing this at all means something overrode the harness.
    if metrics.implement_code is False:
        parts.append("[PLAN ONLY: no code written - not comparable with arm B]")
    return " ".join(parts)


# --- arm B: parse the agent CLI's stream ------------------------------------


#: The four causes of an agent arm's `is_error` tool result, in report order.
DENIAL_READ_BLOCK = "read_block"
DENIAL_APPROVAL = "approval"
DENIAL_TOOL_FAILURE = "tool_failure"
DENIAL_OTHER = "other"
DENIAL_CAUSES: tuple[str, ...] = (
    DENIAL_READ_BLOCK,
    DENIAL_APPROVAL,
    DENIAL_TOOL_FAILURE,
    DENIAL_OTHER,
)
_APPROVAL = re.compile(r"\brequires?\s+approval\b")
_EXIT_CODE = re.compile(r"\A\s*Exit code \d+")


def classify_denial(text: str) -> str:
    """Which cause an `is_error` tool result states, read off the CLI's own wording.

    `read_block`: the text names the read block (`blockReadsOutsideWorkingDirectories`, or the CLI's
    "under the read block" / "cannot be checked against the read block" sentences); `approval`: the
    multi-operation Bash policy ("requires approval" / "require approval"); `tool_failure`: a command that
    ran and exited non-zero (the result opens `Exit code N`); `other`: anything else, including an empty
    text. The two denial causes are the CLI's permission layer; the failure is the tool's. Never raises.
    """
    t = text if isinstance(text, str) else ""
    if "blockReadsOutsideWorkingDirectories" in t or "read block" in t:
        return DENIAL_READ_BLOCK
    if _APPROVAL.search(t):
        return DENIAL_APPROVAL
    if _EXIT_CODE.match(t):
        return DENIAL_TOOL_FAILURE
    return DENIAL_OTHER


def _denial_causes(value: Any) -> dict[str, int] | None:
    """A journal's `denial_causes` back into the four-key mapping, or `None` for anything unreadable."""
    if not isinstance(value, Mapping):
        return None
    return {
        cause: int(value.get(cause, 0)) if isinstance(value.get(cause, 0), int) else 0
        for cause in DENIAL_CAUSES
    }


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content
        )
    return "" if content is None else str(content)


@dataclass
class _StreamMessage:
    """One message of an agent arm's stream, gathered from its `assistant` events:
    the last usage any of them carried, whether one of them carried a `stop_reason`
    (the usage is then the message's final one, not the first chunk's placeholder), and the
    lengths of what its content blocks hold."""

    usage: dict[str, Any] = field(default_factory=dict)
    final: bool = False
    chars: int = 0
    signature_chars: int = 0

    def add(self, message: dict[str, Any]) -> None:
        usage = message.get("usage")
        if isinstance(usage, dict) and usage:
            self.usage = usage
        if message.get("stop_reason"):
            self.final = True
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                self.chars += len(str(block.get("text") or ""))
            elif kind == "tool_use":
                with contextlib.suppress(TypeError, ValueError):
                    self.chars += len(json.dumps(block.get("input") or {}))
            elif kind == "thinking":
                shown = str(block.get("thinking") or "")
                if shown:
                    self.chars += len(shown)
                else:
                    self.signature_chars += len(str(block.get("signature") or ""))

    def count(self, key: str) -> int:
        value = self.usage.get(key, 0) or 0
        return int(value) if isinstance(value, (int, float)) else 0

    def output(self) -> tuple[int, bool]:
        """`(output tokens, estimated)`: the message's own count when its usage is final or no
        smaller than what its content suggests, else the estimate - visible characters at
        `OUTPUT_CHARS_PER_TOKEN` plus a hidden thinking block's signature at
        `SIGNATURE_CHARS_PER_TOKEN`, rounded up."""
        reported = self.count("output_tokens")
        if self.final:
            return reported, False
        estimate = math.ceil(
            self.chars / OUTPUT_CHARS_PER_TOKEN + self.signature_chars / SIGNATURE_CHARS_PER_TOKEN
        )
        return (estimate, True) if estimate > reported else (reported, False)


def parse_stream(lines: Iterable[str]) -> Metrics:
    """Derive arm B's metrics from raw ``stream-json`` lines.

    Always called on a file already written to disk, never on a live pipe: a
    trial costs money and a parse costs nothing, so the raw stream is the
    artifact and everything else is derived from it.
    """
    m = Metrics()
    tool_names: dict[str, str] = {}
    # **Did a terminal `result` event ever assign the token counters?** While this is False,
    # whatever is in `m.usage` is the per-message accumulation below, which is a different
    # measurement wearing the same fields - see the block after the loop, and
    # `TOKEN_SOURCE_STREAM_ACCUMULATION`. One flag rather
    # than a test for "was there a result event", because the two shapes that publish the
    # accumulation are not the same shape and only this question distinguishes both from a
    # healthy parse: a stream truncated before its result event, and a result event that
    # supplied nothing usable. Sticky on purpose - set by the *first* event that assigns, so a
    # later broken one leaves the earlier measurement in place and is still not the
    # accumulation.
    counters_from_result = False
    # The fallback record, one entry per `message.id` - see `_StreamMessage`.
    messages: dict[str, _StreamMessage] = {}
    # Every `is_error` tool result by cause; `None` until the first tool result.
    causes: Counter[str] = Counter()
    saw_tool_result = False

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("type")

        if kind == "system" and ev.get("subtype") == "init":
            # The advertisement arbiter: which tools the CLI actually offered, counted
            # from the stream rather than trusted from configuration - a configured server that
            # failed to connect advertises nothing, and that difference is the whole point.
            tools = ev.get("tools")
            if isinstance(tools, list):
                m.mcp_tools_advertised = sum(
                    1
                    for name in tools
                    if isinstance(name, str) and name.startswith("mcp__lorekeeper__")
                )

        elif kind == "assistant":
            m.turns += 1
            msg = ev.get("message") or {}
            for block in msg.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                m.tool_calls += 1
                name = block.get("name") or ""
                if block.get("id"):
                    tool_names[block["id"]] = name
            # Fallback only; a terminal result event overwrites all of this. Keyed on the
            # message id: the CLI writes one event per content block and each repeats
            # the message's usage, so a sum per event would count one message several times.
            message_id = msg.get("id")
            key = message_id if isinstance(message_id, str) and message_id else f"#{m.turns}"
            messages.setdefault(key, _StreamMessage()).add(msg)

        elif kind == "user":
            msg = ev.get("message") or {}
            for block in msg.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                saw_tool_result = True
                if block.get("is_error") is True:
                    causes[classify_denial(_result_text(block.get("content")))] += 1
                name = tool_names.get(block.get("tool_use_id") or "", "")
                if not name.startswith("mcp__"):
                    continue
                content = block.get("content")
                payload = content if isinstance(content, str) else json.dumps(content)
                # Some servers signal an error in-band with is_error unset, so
                # the payload is checked as well as the flag.
                #
                # **The payload test is imported rather than written here**: a test for the `"error"`
                # *key* would count a result shaped `{"output": "created\n", "error": ""}` - exit 0,
                # empty error - as failed. It is shared by import
                # so the two arms cannot drift into disagreeing about what a failure is;
                # `activity._is_error_result` uses the same predicate.
                if block.get("is_error") or has_in_band_error(payload):
                    m.mcp_calls_failed += 1
                else:
                    m.mcp_calls_executed += 1

        elif kind == "result":
            if isinstance(ev.get("total_cost_usd"), (int, float)):
                m.cost_usd = round(float(ev["total_cost_usd"]), 4)
            if isinstance(ev.get("num_turns"), int):
                m.turns = ev["num_turns"]
            denials = ev.get("permission_denials")
            if isinstance(denials, list):
                m.denied_tool_calls = len(denials)

            model_usage = ev.get("modelUsage") or {}
            # Filtered **once**, before anything reads it: a single non-dict entry would raise
            # `AttributeError` in the flat sums below - outside the try that guards the subprocess,
            # on a trial already paid for. The guard has to be in front of the sums, not only in
            # front of the per-model comprehension.
            entries = {
                model_id: entry
                for model_id, entry in model_usage.items()
                if isinstance(entry, dict)
            }
            if entries:
                # Assignment, not accumulation: this is the authoritative count.
                counters_from_result = True
                m.usage.input_tokens = sum((u.get("inputTokens") or 0) for u in entries.values())
                m.usage.output_tokens = sum((u.get("outputTokens") or 0) for u in entries.values())
                m.usage.cache_read_tokens = sum(
                    (u.get("cacheReadInputTokens") or 0) for u in entries.values()
                )
                m.usage.cache_creation_tokens = sum(
                    (u.get("cacheCreationInputTokens") or 0) for u in entries.values()
                )
                # ...and keep the breakdown the sums destroy. Assigned, not appended, for
                # the same reason: a terminal result event replaces, it does not add to.
                # Every key read with `.get`, because a `modelUsage` entry carrying only
                # the four token counts is a shape that occurs and must not raise.
                m.usage.models = [
                    ModelUsage(
                        model_id=model_id,
                        provider=entry.get("provider") or "",
                        canonical_model=entry.get("canonicalModel") or "",
                        input_tokens=entry.get("inputTokens") or 0,
                        output_tokens=entry.get("outputTokens") or 0,
                        cache_read_tokens=entry.get("cacheReadInputTokens") or 0,
                        cache_creation_tokens=entry.get("cacheCreationInputTokens") or 0,
                        reported_cost_usd=(
                            round(float(entry["costUSD"]), 6)
                            if isinstance(entry.get("costUSD"), (int, float))
                            else None
                        ),
                    )
                    for model_id, entry in entries.items()
                ]
            elif isinstance(ev.get("usage"), dict):
                # **This block is a floor, not a total, and it is marked as one.** Against
                # `modelUsage` the two *uncached* counters can disagree badly while the two cache
                # counters agree. So it is not uniformly a
                # last-request view; it is a view whose agreement with the aggregate varies
                # by field, which is a worse thing to trust than one that is simply wrong.
                # Taken silently as a total it understates input and the arm looks
                # nearly free, so it sets `partial`.
                u = ev["usage"]
                counters_from_result = True
                m.usage.input_tokens = u.get("input_tokens", 0) or 0
                m.usage.output_tokens = u.get("output_tokens", 0) or 0
                m.usage.cache_read_tokens = u.get("cache_read_input_tokens", 0) or 0
                m.usage.cache_creation_tokens = u.get("cache_creation_input_tokens", 0) or 0
                m.usage.partial = True
                # Cleared, not left alone. This shape carries no model id, so anything still
                # in `models` came from an earlier `result` event and describes different
                # numbers.
                m.usage.models = []

    # **Nothing authoritative ever landed, so what is about to be published is the accumulation
    # and it has to say so.** One check rather than three, because the three routes here are one
    # condition: the counters were never replaced. They are
    #   1. no `result` event at all - a stream truncated by the harness's own timeout and
    #      salvaged by `run_agent_arm`;
    #   2. a `result` event whose `modelUsage` was **entirely** unusable - every entry filtered
    #      out by the `isinstance` guard above - and which carried no `usage` block either, so
    #      `entries` was empty and the `elif` could not fire;
    #   3. a `result` event carrying neither key - route 2 with the guard never reached.
    # `cost_usd`, `turns` and `denied_tool_calls` are deliberately left as read: the result event
    # is the only source for all three, and a truncated stream simply has none of them.
    #
    # `models` needs no clearing here, unlike the `usage`-block branch above: the only assignment
    # to it in this function sits inside the branch that also sets `counters_from_result`, so an
    # unreplaced parse cannot be carrying one.
    if saw_tool_result:
        m.denial_causes = {cause: causes.get(cause, 0) for cause in DENIAL_CAUSES}
    if not counters_from_result:
        m.usage.partial = True
        m.usage.token_source = TOKEN_SOURCE_STREAM_ACCUMULATION
        # Each message once, its last usage; output estimated where no final usage came.
        outputs = [message.output() for message in messages.values()]
        m.usage.input_tokens = sum(message.count("input_tokens") for message in messages.values())
        m.usage.cache_read_tokens = sum(
            message.count("cache_read_input_tokens") for message in messages.values()
        )
        m.usage.cache_creation_tokens = sum(
            message.count("cache_creation_input_tokens") for message in messages.values()
        )
        m.usage.output_tokens = sum(tokens for tokens, _ in outputs)
        m.usage.output_estimated = any(estimated for _, estimated in outputs)

    return m


# --- arm X: read what Strands measured -------------------------------------


def usage_from_graph_result(result: Any) -> Usage:
    """Pull measured token counts off a Strands ``GraphResult``.

    Covers only the nodes whose ``AgentResult`` survives into the graph result.
    The caller is responsible for marking the usage partial and recording how
    many developer invocations are missing - see the module docstring.

    **This is the authoritative source and it is labelled as such** -
    ``token_source == TOKEN_SOURCE_GRAPH``. A trial that raises or times out produces no
    ``GraphResult`` at all, and for that case `usage_from_role_harvest` recovers a floor from
    the ledger; the two must never be confusable in the record, which is why both stamp their
    provenance rather than leaving the reader to infer it from a flag.

    **Cache tokens do not reach the graph level.**
    Strands' ``Graph._accumulate_metrics`` accumulates ``inputTokens``, ``outputTokens`` and
    ``totalTokens`` only, so ``GraphResult.accumulated_usage`` never carries a cache key
    under any spelling. Strands' own ``Usage`` TypedDict spells the cache write
    ``cacheWriteInputTokens``, where the agent CLI (arm B) spells it
    ``cacheCreationInputTokens``; both spellings are read.

    So cache is summed from the **per-node** results, which do carry it
    (``NodeResult.accumulated_usage``, set from the agent's metrics), and when no node
    reports a cache key at all the result is
    flagged ``cache_unmeasured`` instead of quietly reading zero.

    One caveat: ``state.results[node_id]`` holds only
    the **last** execution of a revisited node, and an agent's ``EventLoopMetrics`` is
    cumulative for the agent's lifetime, so for a looped node the last entry is that
    role's running total - correct to sum, but only because both effects cancel. The
    graph-level ``inputTokens``/``outputTokens`` have the opposite problem: they *add* each
    execution's cumulative figure, so a node run three times contributes
    U1 + (U1+U2) + (U1+U2+U3). The graph has no
    cycle, so a revisit is not reachable. The
    caveat describes the instrument, not the graph: it applies
    wherever a graph has a loop, and ``developer_invocations`` is the tripwire for that.
    """
    usage = Usage(token_source=TOKEN_SOURCE_GRAPH)
    acc = getattr(result, "accumulated_usage", None) or {}
    if isinstance(acc, dict):
        usage.input_tokens = acc.get("inputTokens", 0) or 0
        usage.output_tokens = acc.get("outputTokens", 0) or 0
    else:
        # A truthy non-dict `accumulated_usage` would otherwise leave both counters at zero
        # with nothing saying so - the one shape in this function where a zero could pass
        # for a measurement.
        usage.partial = True

    # Cache, from **one** source, chosen rather than combined. `GraphState.accumulated_usage`
    # is by construction the sum of the per-node dicts
    # (`acc += node_result.accumulated_usage`), so reading both would double every cache token
    # wherever Strands forwards them. Graph level is
    # preferred when it has the key, because it is the authoritative total; nodes are the
    # fallback.
    per_node: list[dict[str, Any]] = []
    node_results = getattr(result, "results", None)
    if isinstance(node_results, dict):
        for node_result in node_results.values():
            node_usage = getattr(node_result, "accumulated_usage", None)
            if isinstance(node_usage, dict):
                per_node.append(node_usage)

    def _cache_of(sources: list[dict[str, Any]]) -> tuple[int, int, bool]:
        """`(read, write, saw_a_cache_key)` over `sources`, counting each token once."""
        read = write = 0
        seen = False
        for source in sources:
            if "cacheReadInputTokens" in source:
                seen = True
                read += source.get("cacheReadInputTokens") or 0
            # First spelling only. Strands says `cacheWriteInputTokens`, the agent CLI says
            # `cacheCreationInputTokens`; a dict carrying both is the same number twice, not
            # two numbers, so falling through would double it.
            for key in ("cacheWriteInputTokens", "cacheCreationInputTokens"):
                if key in source:
                    seen = True
                    write += source.get(key) or 0
                    break
        return read, write, seen

    graph_read, graph_write, graph_had_key = _cache_of([acc] if isinstance(acc, dict) else [])
    if graph_had_key:
        usage.cache_read_tokens, usage.cache_creation_tokens = graph_read, graph_write
    else:
        usage.cache_read_tokens, usage.cache_creation_tokens, _ = _cache_of(per_node)

    # **Blind is not the same as a measured zero, and only one of them is an instrument
    # defect.** **Bedrock sends the cache keys with value 0 rather than
    # omitting them**, so a
    # node that reported usage at all reports cache too, and a zero from it is a real zero.
    # (Strands copies the keys only `if key in source` and
    # defaults only the three required keys - so the 0 comes from the provider,
    # not from a default.)
    #
    # Having no usage dict to read *at all* is therefore the blind case, and it is the one
    # flagged.
    usage.cache_unmeasured = not graph_had_key and not per_node
    return usage


def _harvested_int(value: Any) -> int | None:
    """``value`` as a token count, or None when it cannot be one.

    The harvest arrives via a ledger, which is read back off disk, so a value here can be
    anything JSON allows. Dropping what is not an integer keeps ``Usage.by_role`` a
    ``dict[str, int]`` - which is what `Metrics.from_dict` (``int(v or 0)``) and every report
    reader already assume, and what a nested object here would make them raise on. A bool is
    rejected rather than counted as 0/1: ``True`` is not one token.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    # An integral float is what a JSON round-trip can leave behind; a fractional one is not a
    # token count and rounding it would invent precision the source never had.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def usage_from_role_harvest(harvested: Any) -> Usage:
    """Build a `Usage` from per-role figures harvested during the run - the **crash path**.

    ``harvested`` is what ``autonomous_agent.activity.usage_by_role(ledger)`` returns:
    ``{role: {token key: int}}``, each role's **running total**, accumulated off
    ``event.agent.event_loop_metrics.accumulated_usage`` after every model call. So summing
    across roles is the whole of the arithmetic - there is nothing to de-duplicate, because
    each role's Agent has its own metrics object and one entry per role. ``{}`` means *not
    harvested* and is treated as such; see below.

    **Why this exists.** `usage_from_graph_result` reads usage once, off the
    ``GraphResult``, and a trial that raises produces no ``GraphResult`` - so without the
    harvest ``billed_tokens`` would be 0 with ``partial`` true while the money was certainly
    spent.

    **The `GraphResult` stays authoritative and this never outranks it.** A completed trial
    has a total; this produces a floor, and the difference travels in the record rather than
    in a convention: ``token_source`` is `TOKEN_SOURCE_ROLE_HARVEST` here and
    `TOKEN_SOURCE_GRAPH` there, so no reader of ``trials.jsonl`` has to guess which instrument
    produced a number. It is the same rule that keeps `Metrics.cost_usd` None for arm X while
    `modelled_cost_usd` stays a free function.

    **``partial`` is true, and that is not a formality.** The harvest covers every *completed*
    model call and misses whatever was in flight when the trial died, plus any tokens the
    failing call itself was billed for - a genuine floor, so the flag stays. A floor with
    counts and a floor of **zero** read
    differently on disk, because a harvest that captured nothing is stamped
    `TOKEN_SOURCE_UNMEASURED` instead - deliberately *not* the harvest label, so a zero is
    never presented as a measurement. ``unaccounted_invocations`` is left at 0 and is the
    caller's to set: nothing here knows how many calls were in flight.

    **Cache coverage depends on what the harvest captured**, and is reported rather than
    assumed. The *graph* level carries no cache key under any spelling (see
    `usage_from_graph_result`); whether the *agent* level does is a property of
    ``accumulated_usage`` as harvested, so every key that arrives is copied - both cache
    spellings are recognised, the first present winning so one number under two names is not
    counted twice - and ``cache_unmeasured`` is set when no role reported a cache key at all.
    That is stricter than `usage_from_graph_result`, which treats a node reporting usage as
    proof it would have reported cache too (Bedrock sends the keys with value 0); here the
    flag follows the keys actually seen.

    **A key this module does not know is carried, not dropped.** It lands in ``by_role``
    verbatim and is deliberately *not* folded into any flat counter: a flat counter has a
    published rate attached to it and an unknown key has none, so summing one in would price
    a token nobody can price - and a derived key like ``totalTokens`` would double the trial.
    """
    by_role: dict[str, dict[str, int]] = {}
    known_spellings = {
        spelling for spellings in HARVESTED_TOKEN_KEYS.values() for spelling in spellings
    }
    if isinstance(harvested, dict):
        for role, counts in harvested.items():
            if not isinstance(counts, dict):
                continue
            kept: dict[str, int] = {}
            for canonical, spellings in HARVESTED_TOKEN_KEYS.items():
                for spelling in spellings:
                    if spelling not in counts:
                        continue
                    as_int = _harvested_int(counts[spelling])
                    if as_int is None:
                        continue
                    # First usable spelling only, then on to the next counter: a dict carrying
                    # `cacheWriteInputTokens` *and* `cacheCreationInputTokens` is one number
                    # under two names, and adding both would double every cache write.
                    kept[canonical] = as_int
                    break
            # ...and everything else, under the name it arrived with. An unused alias of a
            # counter already taken above is skipped rather than carried as an unknown key -
            # it is a known key that lost a tie, not a new measurement.
            for key, value in counts.items():
                name = str(key)
                if name in known_spellings:
                    continue
                as_int = _harvested_int(value)
                if as_int is not None:
                    kept[name] = as_int
            by_role[str(role)] = kept

    # **"Not harvested" is not "all zero".** No role carrying a single usable key means the
    # harvest is silent - the trial died before any model call, or the harvest never ran - and
    # a zero from a silent instrument is not an observation. A key *present* with
    # value 0 is the opposite: a real measured zero, and it takes the harvest label below.
    if not any(by_role.values()):
        return Usage(
            token_source=TOKEN_SOURCE_UNMEASURED,
            partial=True,
            cache_unmeasured=True,
            by_role=by_role,
        )

    usage = Usage(token_source=TOKEN_SOURCE_ROLE_HARVEST, partial=True, by_role=by_role)
    for counts in by_role.values():
        usage.input_tokens += counts.get("input_tokens", 0)
        usage.output_tokens += counts.get("output_tokens", 0)
        usage.cache_read_tokens += counts.get("cache_read_tokens", 0)
        usage.cache_creation_tokens += counts.get("cache_creation_tokens", 0)
    usage.cache_unmeasured = not any(
        field in counts for counts in by_role.values() for field in _HARVESTED_CACHE_FIELDS
    )
    return usage


def node_order(result: Any) -> list[str]:
    """Node ids in execution order, for auditing which roles actually ran."""
    order = getattr(result, "execution_order", None) or []
    out: list[str] = []
    for node in order:
        name = getattr(node, "node_id", None) or getattr(node, "id", None)
        out.append(str(name) if name is not None else str(node))
    return out
