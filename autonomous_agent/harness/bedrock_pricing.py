"""Bedrock rate cards from the AWS Price List Query API, cached on disk, never raising.

A leaf. `accounting.py` prices every arm from a **static** table;
this module fetches the same four dimensions - input, output, cache read, 5-minute cache write - for
one model and one region from `pricing.get_products` and hands them back as a `FetchedRateCard`
whose `to_rate_card()` is an `accounting.RateCard` the harness installs for the run
(`accounting.install_rate_cards`). Its `source` travels with the figure: `price-list-api <yyyy-mm-dd>`
for a fresh answer, `price-list-api (cached <dd/mm/yyyy>)` for a stale cache the API could not refresh,
and the static table's own name when this module returned None.

**Where the prices live.** The Query API answers only in `us-east-1` and `ap-south-1`; Bedrock model
rates sit under two service codes - `AmazonBedrock` for Amazon-billed models and
`AmazonBedrockFoundationModels` for the Marketplace-billed ones (Anthropic, OpenAI) - and are keyed
by the product's `servicename` (`Claude Fable 5.1 (Amazon Bedrock Edition)`), not by a model id. The
API returns per-1K or per-1M-token rates depending on the model, so every dimension is normalised
to **USD per million tokens**, the unit `accounting.py` prices in. The call needs credentials
(`pricing:GetProducts`) but the prices are public and account-independent.

**Never raises.** `NoCredentialsError`, `ClientError` (AccessDenied), `EndpointConnectionError`, no
entry, a malformed one - every exception is one `logging` line naming the exception class only (a
message may carry a value) and `None`; the caller falls back to the static table and says so. The
disk cache (`CACHE_DIR`, gitignored) is read before the API and kept after it, so a box that fetched
once prices offline for `DEFAULT_MAX_AGE_DAYS` and keeps the stale card, labelled, when the API is
unreachable. `boto3` is imported only on the path where no client was injected.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from autonomous_agent.harness import harness_config
from autonomous_agent.harness.accounting import RateCard, canonical_model_name

log = logging.getLogger(__name__)

#: The Query API's endpoint region. It answers only here and in `ap-south-1`, whatever region the
#: prices are asked *for* (`regionCode` is a filter, not the endpoint).
PRICE_LIST_ENDPOINT_REGION: str = harness_config.default("price_list_region")

#: Price List service code by model vendor. Anthropic and OpenAI models are Marketplace-billed and
#: live under `AmazonBedrockFoundationModels`; Amazon's own models under `AmazonBedrock`.
SERVICE_CODES: Mapping[str, str] = {
    "anthropic": "AmazonBedrockFoundationModels",
    "openai": "AmazonBedrockFoundationModels",
    "amazon": "AmazonBedrock",
}

#: `servicename` per canonical model name (`accounting.canonical_model_name`). Keyed by the
#: canonical name so a model spelled `us.anthropic.…`, `global.anthropic.…` or bare reaches one
#: entry. A name absent here asks `get_attribute_values` for every servicename and takes the single
#: one carrying every word of the family - see `_discover_servicename`.
SERVICE_NAMES: Mapping[str, str] = {
    "claude-fable-5-2": "Claude Fable 5.2 (Amazon Bedrock Edition)",
    "claude-fable-5-1": "Claude Fable 5.1 (Amazon Bedrock Edition)",
    "claude-fable-5": "Claude Fable 5 (Amazon Bedrock Edition)",
    "claude-opus-5-5": "Claude Opus 5.5 (Amazon Bedrock Edition)",
    "claude-opus-5": "Claude Opus 5 (Amazon Bedrock Edition)",
    "claude-opus-4-8": "Claude Opus 4.8 (Amazon Bedrock Edition)",
    "claude-opus-4-7": "Claude Opus 4.7 (Amazon Bedrock Edition)",
    "claude-opus-4-6": "Claude Opus 4.6 (Amazon Bedrock Edition)",
    "claude-sonnet-5": "Claude Sonnet 5 (Amazon Bedrock Edition)",
    "claude-sonnet-4-6": "Claude Sonnet 4.6 (Amazon Bedrock Edition)",
    "claude-haiku-4-5": "Claude Haiku 4.5 (Amazon Bedrock Edition)",
}

#: Where fetched cards are kept: the project file's `[harness] pricing_cache_dir` under the checkout,
#: anchored on this file rather than the working directory so the harness finds the same cache
#: whichever directory it was launched from. One file per servicename and region.
CACHE_DIR = Path(__file__).resolve().parents[2] / str(harness_config.default("pricing_cache_dir"))

#: How long a cached card is used before the API is asked again.
DEFAULT_MAX_AGE_DAYS: int = harness_config.default("pricing_cache_max_age_days")

#: The source prefix every fetched card carries; `accounting.STATIC_TABLE_SOURCE` is the other one.
SOURCE_PREFIX = "price-list-api"

#: The dimension kinds a card is built from, and the ones a `RateCard` needs.
DIMENSIONS = ("input", "output", "cache_read", "cache_write")
REQUIRED_DIMENSIONS = ("input", "output", "cache_read")

#: Attributes whose values join the description to classify a dimension.
_CLASSIFYING_ATTRIBUTES = ("usagetype", "inferenceType", "operation", "feature", "model")
_SKIP_WORDS = ("batch", "provisioned", "reserved", "latency")
_HOUR_WRITE = re.compile(r"\b1h\b|1 hour|\bhour\b")


# --- normalisation ------------------------------------------------------------------------------


def vendor_of(model_id: str) -> str:
    """The vendor segment of a Bedrock id - `us.anthropic.claude-…` -> `anthropic`; a bare
    `claude-…` is Anthropic's; anything else without a segment is `""` (no service code)."""
    name = model_id.strip().lower()
    for prefix in ("global.", "us.", "eu.", "apac.", "us-gov."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if "." in name:
        return name.split(".", 1)[0]
    return "anthropic" if name.startswith("claude") else ""


def family_words(canonical: str) -> tuple[str, ...]:
    """The words a servicename must carry for `canonical`: alphabetic parts capitalised, runs of
    numeric parts joined with dots - `claude-fable-5-1` -> `("Claude", "Fable", "5.1")`."""
    words: list[str] = []
    version: list[str] = []
    for part in canonical.split("-"):
        if part.isdigit():
            version.append(part)
            continue
        if version:
            words.append(".".join(version))
            version = []
        if part:
            words.append(part.capitalize())
    if version:
        words.append(".".join(version))
    return tuple(words)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def usd_per_mtok(price: float, unit: str) -> float:
    """`price` per `unit` as USD per million tokens: `1K`/`1000`/`thousand` x1,000; `1M`/`million`
    x1; a bare `tokens`/`token` x1,000,000. Any other unit (`Hrs`, a provisioned unit's) is a
    `ValueError` - the caller classifies before it normalises, so reaching one is a malformed entry.
    Rounded to 6 places so `0.011 x 1,000` reads `11.0` and not `11.000000000000002`."""
    u = unit.strip().lower()
    if "1k" in u or "1000" in u or "thousand" in u:
        factor = 1_000.0
    elif "1m" in u or "million" in u:
        factor = 1.0
    elif "token" in u:
        factor = 1_000_000.0
    else:
        raise ValueError(f"not a token unit: {unit!r}")
    return round(float(price) * factor, 6)


def classify_dimension(
    attributes: Mapping[str, str], description: str, *, want_global: bool = False
) -> str | None:
    """Which of the four dimensions this price is - or None when it is not one of them.

    Over the lowercase join of the classifying attributes (`usagetype`, `inferenceType`,
    `operation`, `feature`, `model`) and the dimension's `description`: skip `batch`,
    `provisioned`, `reserved`, `latency`; skip the Global / cross-region column unless
    `want_global` (and, when it is wanted, skip everything else); skip a write naming
    `1h`/`1 hour`/`hour`; then `cache`+`read` -> `cache_read`, `cache`+(`write`|`creation`) ->
    `cache_write`, `input` -> `input`, `output`|`response` -> `output`. The cache tests run first
    because the Regional spelling puts `Input` inside a cache name (`Cache Read Input Tokens`).
    """
    parts = [str(attributes.get(key) or "") for key in _CLASSIFYING_ATTRIBUTES]
    text = " ".join(parts + [description]).lower()
    if any(word in text for word in _SKIP_WORDS):
        return None
    is_global = "global" in text or "cross-region" in text
    if is_global != want_global:
        return None
    if "cache" in text and "read" in text:
        return "cache_read"
    if "cache" in text and ("write" in text or "creation" in text):
        if _HOUR_WRITE.search(text):
            return None
        return "cache_write"
    if "input" in text:
        return "input"
    if "output" in text or "response" in text:
        return "output"
    return None


# --- the card -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchedRateCard:
    """One model's four dimensions in one region, USD per million tokens, with their provenance."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float
    cache_write_usd_per_mtok: float | None
    servicename: str
    region: str
    #: ISO-8601 UTC, when the API answered.
    fetched_at: str
    #: `price-list-api <date>` fresh, `price-list-api (cached dd/mm/yyyy)` stale.
    source: str
    #: Every `usagetype` that contributed a dimension, for the record.
    usagetypes: tuple[str, ...] = ()

    def to_rate_card(self) -> RateCard:
        return RateCard(
            self.input_usd_per_mtok,
            self.output_usd_per_mtok,
            cache_read_usd_per_mtok_override=self.cache_read_usd_per_mtok,
            cache_write_5m_usd_per_mtok_override=self.cache_write_usd_per_mtok,
        )

    def as_record(self) -> dict[str, Any]:
        """The run-meta payload for this model."""
        return {
            "source": self.source,
            "fetched_at": self.fetched_at,
            "input": self.input_usd_per_mtok,
            "output": self.output_usd_per_mtok,
            "cache_read": self.cache_read_usd_per_mtok,
            "cache_write": self.cache_write_usd_per_mtok,
            "servicename": self.servicename,
            "region": self.region,
        }

    def fetched_moment(self) -> datetime | None:
        try:
            moment = datetime.fromisoformat(self.fetched_at)
        except ValueError:
            return None
        return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _fresh_source(now: datetime) -> str:
    return f"{SOURCE_PREFIX} {now:%Y-%m-%d}"


def _cached_source(fetched: datetime | None) -> str:
    when = f"{fetched:%d/%m/%Y}" if fetched is not None else "date unknown"
    return f"{SOURCE_PREFIX} (cached {when})"


# --- the API ------------------------------------------------------------------------------------


def _discover_servicename(client: Any, service_code: str, canonical: str) -> str | None:
    """`get_attribute_values(ServiceCode, AttributeName="servicename")`, and the single value that
    carries every word of the family as a whole word (`5` does not match `5.5`); none or several
    is None, because a guess here prices one model at another's rates."""
    words = family_words(canonical)
    if not words:
        return None
    patterns = [
        re.compile(rf"(?<![\w.]){re.escape(word)}(?![\w.])", re.IGNORECASE) for word in words
    ]
    matches: list[str] = []
    kwargs: dict[str, Any] = {"ServiceCode": service_code, "AttributeName": "servicename"}
    while True:
        page = client.get_attribute_values(**kwargs)
        for item in page.get("AttributeValues", []):
            value = str(item.get("Value") or "")
            if value and all(p.search(value) for p in patterns):
                matches.append(value)
        token = page.get("NextToken")
        if not token:
            break
        kwargs = {**kwargs, "NextToken": token}
    return matches[0] if len(matches) == 1 else None


def fetch_rate_card(
    model_id: str, region: str, *, client: Any = None, now: datetime | None = None
) -> FetchedRateCard | None:
    """`model_id`'s card for `region` from the Price List Query API, or None - never raises.

    `client` is a `boto3.client("pricing")` or a stand-in with `get_paginator("get_products")` and
    `get_attribute_values`; None builds boto3's on `PRICE_LIST_ENDPOINT_REGION` (imported here, on
    this path only). `now` is the clock for `fetched_at` (None = UTC now). Every `PriceList` string
    is `json.loads`-ed and every `terms.OnDemand.*.priceDimensions.*` classified by
    `classify_dimension`; a dimension published under two names must agree to 1e-9 or the card is
    malformed. A card needs input, output and cache read; the 5-minute write may be absent.
    """
    moment = now or datetime.now(UTC)
    try:
        canonical, is_global = canonical_model_name(model_id)
        service_code = SERVICE_CODES.get(vendor_of(model_id))
        if service_code is None:
            log.warning("price list: no service code for %r; the static table prices it", model_id)
            return None
        if client is None:
            import boto3  # type: ignore[import-untyped]

            client = boto3.client("pricing", region_name=PRICE_LIST_ENDPOINT_REGION)
        servicename = SERVICE_NAMES.get(canonical) or _discover_servicename(
            client, service_code, canonical
        )
        if not servicename:
            log.warning("price list: no servicename for %r; the static table prices it", model_id)
            return None
        filters = [
            {"Type": "TERM_MATCH", "Field": "servicename", "Value": servicename},
            {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
        ]
        prices: dict[str, float] = {}
        usagetypes: list[str] = []
        paginator = client.get_paginator("get_products")
        for page in paginator.paginate(ServiceCode=service_code, Filters=filters):
            for raw in page.get("PriceList", []):
                entry = json.loads(raw) if isinstance(raw, str) else raw
                product = entry.get("product") or {}
                attributes = product.get("attributes") or {}
                for offer in (entry.get("terms") or {}).get("OnDemand", {}).values():
                    for dimension in (offer.get("priceDimensions") or {}).values():
                        kind = classify_dimension(
                            attributes,
                            str(dimension.get("description") or ""),
                            want_global=is_global,
                        )
                        if kind is None:
                            continue
                        usd = usd_per_mtok(
                            float(dimension["pricePerUnit"]["USD"]),
                            str(dimension.get("unit") or ""),
                        )
                        if kind in prices and abs(prices[kind] - usd) > 1e-9:
                            log.warning(
                                "price list: %s published twice for %r in %s (%s vs %s); the static "
                                "table prices it",
                                kind,
                                model_id,
                                region,
                                prices[kind],
                                usd,
                            )
                            return None
                        prices[kind] = usd
                        usagetype = str(attributes.get("usagetype") or "")
                        if usagetype and usagetype not in usagetypes:
                            usagetypes.append(usagetype)
        missing = [kind for kind in REQUIRED_DIMENSIONS if kind not in prices]
        if missing:
            log.warning(
                "price list: no %s dimension for %r in %s; the static table prices it",
                "/".join(missing),
                model_id,
                region,
            )
            return None
        return FetchedRateCard(
            input_usd_per_mtok=prices["input"],
            output_usd_per_mtok=prices["output"],
            cache_read_usd_per_mtok=prices["cache_read"],
            cache_write_usd_per_mtok=prices.get("cache_write"),
            servicename=servicename,
            region=region,
            fetched_at=moment.replace(microsecond=0).isoformat(),
            source=_fresh_source(moment),
            usagetypes=tuple(usagetypes),
        )
    except Exception as exc:  # noqa: BLE001 - the contract: one line, the class only, None
        log.warning(
            "price list: %s for %r in %s; the static table prices it",
            type(exc).__name__,
            model_id,
            region,
        )
        return None


# --- the cache ----------------------------------------------------------------------------------


def cache_path(model_id: str, region: str, cache_dir: Path | None = None) -> Path:
    """`<slug(servicename)>-<region>.json` under `cache_dir` (default `CACHE_DIR`); a family
    `SERVICE_NAMES` does not map is filed under its canonical name, the one key known offline."""
    canonical, _ = canonical_model_name(model_id)
    return (
        cache_dir or CACHE_DIR
    ) / f"{_slug(SERVICE_NAMES.get(canonical, canonical))}-{region}.json"


def _read_cache(path: Path) -> FetchedRateCard | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return FetchedRateCard(
            input_usd_per_mtok=float(record["input"]),
            output_usd_per_mtok=float(record["output"]),
            cache_read_usd_per_mtok=float(record["cache_read"]),
            cache_write_usd_per_mtok=(
                float(record["cache_write"]) if record.get("cache_write") is not None else None
            ),
            servicename=str(record["servicename"]),
            region=str(record["region"]),
            fetched_at=str(record["fetched_at"]),
            source=str(record["source"]),
            usagetypes=tuple(str(u) for u in record.get("usagetypes") or ()),
        )
    except Exception:  # noqa: BLE001 - a missing or unreadable cache is simply no cache
        return None


def _write_cache(path: Path, card: FetchedRateCard) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {**card.as_record(), "usagetypes": list(card.usagetypes)}
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        log.warning("price list: cache not written (%s)", type(exc).__name__)


def load_rate_card(
    model_id: str,
    region: str,
    *,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    client: Any = None,
    now: datetime | None = None,
    cache_dir: Path | None = None,
    offline: bool = False,
) -> FetchedRateCard | None:
    """The cached card when fresh; else fetched and the cache rewritten; else the cached card
    however old, its source reading `(cached dd/mm/yyyy)`; else None. Never raises.

    `offline` skips the API entirely - a fresh or stale cache is returned, labelled, and nothing
    else - which is what the harness does when it was handed no client factory (the programmatic
    `main()`, every test): the network is reached only from the command line.
    """
    moment = now or datetime.now(UTC)
    path = cache_path(model_id, region, cache_dir)
    cached = _read_cache(path)
    if cached is not None:
        fetched = cached.fetched_moment()
        if fetched is not None and moment - fetched <= timedelta(days=max_age_days):
            return cached
    if not offline:
        fresh = fetch_rate_card(model_id, region, client=client, now=moment)
        if fresh is not None:
            _write_cache(path, fresh)
            return fresh
    if cached is not None:
        return replace(cached, source=_cached_source(cached.fetched_moment()))
    return None
