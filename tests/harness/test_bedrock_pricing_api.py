"""`autonomous_agent/harness/bedrock_pricing.py` against a fake Price List client.

The name: `test_bedrock_pricing.py` beside this file is the **network probe** that re-derives the
static constants from AWS's offer file - a `test_` filename by layout only, with no test functions -
so the leaf's own tests live here. Nothing here calls AWS: every test hands the leaf a `FakePricingClient` shaped like
`boto3.client("pricing")` - `get_paginator("get_products").paginate(**kwargs)` yielding pages whose
`PriceList` holds JSON strings, and `get_attribute_values(**kwargs)` - and the fake records the
`ServiceCode` and `Filters` it was sent, so the request is asserted and not just the answer.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import NoCredentialsError  # type: ignore[import-untyped]

from autonomous_agent.harness.accounting import (
    BEDROCK_US_EAST_1_RATES,
    STATIC_TABLE_SOURCE,
    clear_installed_rate_cards,
    rate_card_for,
    rate_source_for,
)
from autonomous_agent.harness.bedrock_pricing import (
    SERVICE_CODES,
    SERVICE_NAMES,
    FetchedRateCard,
    classify_dimension,
    fetch_rate_card,
    load_rate_card,
    usd_per_mtok,
)

FABLE = "us.anthropic.claude-fable-5-1"
FABLE_SERVICENAME = "Claude Fable 5.1 (Amazon Bedrock Edition)"
REGION = "us-east-1"
T0 = datetime(2026, 9, 26, 9, 30, tzinfo=UTC)


# --- the fake ---------------------------------------------------------------------------------


def _entry(
    *,
    servicename: str,
    usagetype: str,
    description: str,
    unit: str,
    usd: str,
    sku: str,
    inference_type: str = "Standard",
    region: str = REGION,
) -> dict[str, Any]:
    """One `PriceList` entry the way the Query API returns it (before `json.dumps`)."""
    term = f"{sku}.JRTCKXETXF"
    return {
        "product": {
            "productFamily": "Bedrock Foundation Model",
            "sku": sku,
            "attributes": {
                "servicename": servicename,
                "regionCode": region,
                "location": "US East (N. Virginia)",
                "usagetype": usagetype,
                "inferenceType": inference_type,
                "operation": "",
            },
        },
        "serviceCode": "AmazonBedrockFoundationModels",
        "terms": {
            "OnDemand": {
                term: {
                    "priceDimensions": {
                        f"{term}.6YS6EN2CT7": {
                            "unit": unit,
                            "description": f"AWS Marketplace software usage|{region}|{description}",
                            "pricePerUnit": {"USD": usd},
                            "beginRange": "0",
                            "endRange": "Inf",
                        }
                    },
                    "sku": sku,
                    "offerTermCode": "JRTCKXETXF",
                }
            }
        },
        "version": "20260926000000",
        "publicationDate": "2026-09-26T00:00:00Z",
    }


def _fable_per_1k(servicename: str = FABLE_SERVICENAME) -> list[dict[str, Any]]:
    """Fable 5.1's us-east-1 column per 1K tokens, plus the distractors a real answer carries."""
    prefix = "USE1-anthropic.claude-fable-5-1"
    return [
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-input-tokens-standard",
            description="Input Tokens - Standard",
            unit="1K tokens",
            usd="0.011",
            sku="SKUIN",
        ),
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-output-tokens-standard",
            description="Output Tokens - Standard",
            unit="1K tokens",
            usd="0.055",
            sku="SKUOUT",
        ),
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-cache-read-tokens-standard",
            description="Cache Read Tokens - Standard",
            unit="1K tokens",
            usd="0.000275",
            sku="SKUCR",
        ),
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-cache-write-tokens-standard",
            description="Cache Write Tokens - Standard",
            unit="1K tokens",
            usd="0.01375",
            sku="SKUCW",
        ),
        # Distractors: the 1-hour write, the Global column, batch, and a provisioned unit whose
        # `Hrs` unit would fail the normaliser if it were ever classified.
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-cache-write-1h-tokens-standard",
            description="Cache Write Tokens (1h TTL) - Standard",
            unit="1K tokens",
            usd="0.022",
            sku="SKUCW1H",
        ),
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-input-tokens-cross-region-global",
            description="Input Tokens - Standard, Global",
            unit="1K tokens",
            usd="0.010",
            sku="SKUGLOBAL",
        ),
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-batch-input-tokens-standard",
            description="Batch Input Tokens - Standard",
            unit="1K tokens",
            usd="0.0055",
            sku="SKUBATCH",
        ),
        _entry(
            servicename=servicename,
            usagetype=f"{prefix}-provisioned-model-units",
            description="Provisioned Throughput per model unit per hour",
            unit="Hrs",
            usd="39.60",
            sku="SKUPT",
            inference_type="Provisioned",
        ),
    ]


class FakePricingClient:
    """`boto3.client("pricing")`'s two calls, recording what they were asked."""

    def __init__(
        self,
        entries: Sequence[dict[str, Any]] = (),
        *,
        attribute_values: Sequence[str] = (),
        raises: Exception | None = None,
    ) -> None:
        self.entries = list(entries)
        self.attribute_values = list(attribute_values)
        self.raises = raises
        self.service_codes: list[str] = []
        self.filters: list[dict[str, str]] = []
        self.calls = 0
        self.attribute_calls: list[dict[str, Any]] = []

    def get_paginator(self, name: str) -> Any:
        assert name == "get_products", name
        client = self

        class _Paginator:
            def paginate(self, **kwargs: Any) -> Iterator[dict[str, Any]]:
                client.calls += 1
                if client.raises is not None:
                    raise client.raises
                client.service_codes.append(kwargs["ServiceCode"])
                client.filters = list(kwargs.get("Filters", []))
                # Two pages, so the leaf is shown to walk the paginator rather than one page.
                half = len(client.entries) // 2
                yield {"PriceList": [json.dumps(e) for e in client.entries[:half]]}
                yield {"PriceList": [json.dumps(e) for e in client.entries[half:]]}

        return _Paginator()

    def get_attribute_values(self, **kwargs: Any) -> dict[str, Any]:
        self.attribute_calls.append(dict(kwargs))
        if self.raises is not None:
            raise self.raises
        return {"AttributeValues": [{"Value": v} for v in self.attribute_values]}


@pytest.fixture(autouse=True)
def _no_installed_cards() -> Iterator[None]:
    clear_installed_rate_cards()
    yield
    clear_installed_rate_cards()


# --- the tests --------------------------------------------------------------------------------


def test_the_fable_servicename_and_region_filters_are_sent() -> None:
    """Anthropic is Marketplace-billed: `AmazonBedrockFoundationModels`, keyed by `servicename`
    (not by model id) and `regionCode`, both as `TERM_MATCH` filters."""
    fake = FakePricingClient(_fable_per_1k())
    card = fetch_rate_card(FABLE, REGION, client=fake, now=T0)

    assert SERVICE_CODES["anthropic"] == "AmazonBedrockFoundationModels"
    assert fake.service_codes == ["AmazonBedrockFoundationModels"]
    assert {
        "Type": "TERM_MATCH",
        "Field": "servicename",
        "Value": FABLE_SERVICENAME,
    } in fake.filters
    assert {"Type": "TERM_MATCH", "Field": "regionCode", "Value": REGION} in fake.filters
    assert fake.attribute_calls == [], "a mapped family never asks get_attribute_values"

    assert isinstance(card, FetchedRateCard)
    assert card.servicename == FABLE_SERVICENAME and card.region == REGION
    assert card.input_usd_per_mtok == pytest.approx(11.0)
    assert card.output_usd_per_mtok == pytest.approx(55.0)
    assert card.source == "price-list-api 2026-09-26"
    assert card.fetched_at.startswith("2026-09-26T09:30")


def test_per_1k_and_per_1m_units_normalise_to_usd_per_mtok() -> None:
    assert usd_per_mtok(0.011, "1K tokens") == pytest.approx(11.0)
    assert usd_per_mtok(11.0, "1M tokens") == pytest.approx(11.0)
    assert usd_per_mtok(0.011, "1000 tokens") == pytest.approx(11.0)
    assert usd_per_mtok(0.011, "thousand tokens") == pytest.approx(11.0)
    assert usd_per_mtok(11.0, "million tokens") == pytest.approx(11.0)
    assert usd_per_mtok(0.000011, "tokens") == pytest.approx(11.0)
    with pytest.raises(ValueError):
        usd_per_mtok(39.60, "Hrs")


def test_the_four_dimensions_are_classified_and_batch_and_provisioned_are_ignored() -> None:
    prefix = "USE1-anthropic.claude-fable-5-1"

    def classify(usagetype: str, description: str, inference_type: str = "Standard") -> str | None:
        attributes = {"usagetype": usagetype, "inferenceType": inference_type}
        return classify_dimension(
            attributes, f"AWS Marketplace software usage|us-east-1|{description}"
        )

    assert classify(f"{prefix}-input-tokens-standard", "Input Tokens - Standard") == "input"
    assert classify(f"{prefix}-output-tokens-standard", "Output Tokens - Standard") == "output"
    # The Opus spelling: `Million Response Tokens Standard` is the output dimension.
    assert classify("USE1-...-response-tokens", "Million Response Tokens Standard") == "output"
    assert (
        classify(f"{prefix}-cache-read-tokens-standard", "Cache Read Tokens - Standard")
        == "cache_read"
    )
    # The Regional spelling carries `Input` inside a cache name; cache wins.
    assert classify("USE1-...", "Million Cache Read Input Tokens Regional") == "cache_read"
    assert (
        classify(f"{prefix}-cache-write-tokens-standard", "Cache Write Tokens - Standard")
        == "cache_write"
    )
    assert classify("USE1-...", "Cache Write Input Token Count (Regional)") == "cache_write"
    # Skipped: the 1-hour write, batch, provisioned, reserved, latency-optimised, and Global.
    assert classify(f"{prefix}-cache-write-1h", "Cache Write Tokens (1h TTL) - Standard") is None
    assert classify("USE1-...", "Million 1 hour Cache Write Input Tokens Regional") is None
    assert (
        classify(f"{prefix}-batch-input-tokens-standard", "Batch Input Tokens - Standard") is None
    )
    assert classify(f"{prefix}-provisioned-model-units", "Provisioned", "Provisioned") is None
    assert classify("USE1-...-reserved", "Reserved Input Tokens") is None
    assert classify("USE1-...", "Input Tokens - Latency Optimized") is None
    assert classify(f"{prefix}-input-tokens-cross-region-global", "Input Tokens - Standard") is None
    assert classify(f"{prefix}-input-tokens", "Input Tokens - Standard, Global") is None
    # ... unless the caller asked for the Global column, when only that column counts.
    attributes = {"usagetype": f"{prefix}-input-tokens-cross-region-global"}
    assert classify_dimension(attributes, "Input Tokens - Standard, Global", want_global=True)
    assert (
        classify_dimension(
            {"usagetype": f"{prefix}-input-tokens-standard"}, "Input", want_global=True
        )
        is None
    )

    card = fetch_rate_card(FABLE, REGION, client=FakePricingClient(_fable_per_1k()), now=T0)
    assert card is not None
    assert card.input_usd_per_mtok == pytest.approx(11.0)
    assert card.output_usd_per_mtok == pytest.approx(55.0)
    assert card.cache_read_usd_per_mtok == pytest.approx(0.275)
    assert card.cache_write_usd_per_mtok == pytest.approx(13.75)
    assert set(card.usagetypes) == {
        f"{prefix}-input-tokens-standard",
        f"{prefix}-output-tokens-standard",
        f"{prefix}-cache-read-tokens-standard",
        f"{prefix}-cache-write-tokens-standard",
    }, "the distractors are not part of the card"
    rate_card = card.to_rate_card()
    assert rate_card.input_usd_per_mtok == pytest.approx(11.0)
    assert rate_card.cache_read_usd_per_mtok == pytest.approx(0.275)
    assert rate_card.cache_write_5m_usd_per_mtok == pytest.approx(13.75)
    record = card.as_record()
    assert set(record) >= {
        "source",
        "fetched_at",
        "input",
        "output",
        "cache_read",
        "cache_write",
        "servicename",
        "region",
    }
    assert record["input"] == pytest.approx(11.0) and record["cache_write"] == pytest.approx(13.75)


def test_no_credentials_yields_none_and_the_static_table_prices_the_usage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Any exception is one log line naming the class, and None; the static table still prices."""
    fake = FakePricingClient(raises=NoCredentialsError())
    with caplog.at_level(logging.WARNING, logger="autonomous_agent.harness.bedrock_pricing"):
        assert fetch_rate_card(FABLE, REGION, client=fake, now=T0) is None
        assert load_rate_card(FABLE, REGION, client=fake, now=T0, cache_dir=tmp_path) is None
    assert any("NoCredentialsError" in r.getMessage() for r in caplog.records)
    assert rate_card_for(FABLE) is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_source_for(FABLE) == STATIC_TABLE_SOURCE
    assert rate_source_for(FABLE) == "static table (price list of 2026-09-11)"
    assert not list(tmp_path.iterdir()), "nothing is cached when nothing was fetched"


def test_the_cache_round_trip(tmp_path: Path) -> None:
    """Fresh -> no call; stale (8 days) -> refetch and rewrite; refetch failing -> the stale card
    with `(cached dd/mm/yyyy)` in its source."""
    first = FakePricingClient(_fable_per_1k())
    card = load_rate_card(FABLE, REGION, client=first, now=T0, cache_dir=tmp_path)
    assert card is not None and first.calls == 1
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and files[0].name.endswith(f"-{REGION}.json")
    on_disk = json.loads(files[0].read_text(encoding="utf-8"))
    assert on_disk["input"] == pytest.approx(11.0) and on_disk["usagetypes"]

    # Fresh: the cache answers and the client is never asked.
    idle = FakePricingClient(_fable_per_1k())
    fresh = load_rate_card(
        FABLE, REGION, client=idle, now=T0 + timedelta(days=1), cache_dir=tmp_path
    )
    assert fresh is not None and idle.calls == 0
    assert fresh.source == "price-list-api 2026-09-26"

    # Stale: refetched and rewritten, with the new answer and the new date.
    entries = _fable_per_1k()
    entries[0]["terms"]["OnDemand"]["SKUIN.JRTCKXETXF"]["priceDimensions"][
        "SKUIN.JRTCKXETXF.6YS6EN2CT7"
    ]["pricePerUnit"]["USD"] = "0.012"
    later = FakePricingClient(entries)
    at_8d = T0 + timedelta(days=8)
    refetched = load_rate_card(FABLE, REGION, client=later, now=at_8d, cache_dir=tmp_path)
    assert refetched is not None and later.calls == 1
    assert refetched.input_usd_per_mtok == pytest.approx(12.0)
    assert refetched.source == "price-list-api 2026-10-04"
    assert json.loads(files[0].read_text(encoding="utf-8"))["input"] == pytest.approx(12.0)

    # Stale again and the refetch fails: the stale card, its source saying when it was fetched.
    broken = FakePricingClient(raises=NoCredentialsError())
    stale = load_rate_card(
        FABLE, REGION, client=broken, now=at_8d + timedelta(days=8), cache_dir=tmp_path
    )
    assert stale is not None and broken.calls == 1
    assert stale.input_usd_per_mtok == pytest.approx(12.0)
    assert stale.source == "price-list-api (cached 04/10/2026)"

    # `offline`: the cache however old, never a call - the programmatic harness path.
    quiet = FakePricingClient(_fable_per_1k())
    off = load_rate_card(
        FABLE,
        REGION,
        client=quiet,
        now=at_8d + timedelta(days=30),
        cache_dir=tmp_path,
        offline=True,
    )
    assert off is not None and quiet.calls == 0 and "(cached 04/10/2026)" in off.source


def test_an_unmapped_family_falls_back_to_get_attribute_values() -> None:
    """A canonical name absent from `SERVICE_NAMES` asks the API for every servicename and takes
    the single one carrying every word of the family; none - or several - is None."""
    unmapped = "us.anthropic.claude-sonnet-6"
    assert "claude-sonnet-6" not in SERVICE_NAMES
    servicename = "Claude Sonnet 6 (Amazon Bedrock Edition)"
    fake = FakePricingClient(
        _fable_per_1k(servicename),
        attribute_values=[
            "Claude Sonnet 4.6 (Amazon Bedrock Edition)",
            servicename,
            "Claude Sonnet 6.5 (Amazon Bedrock Edition)",
            FABLE_SERVICENAME,
        ],
    )
    card = fetch_rate_card(unmapped, REGION, client=fake, now=T0)
    assert card is not None and card.servicename == servicename
    assert fake.attribute_calls == [
        {"ServiceCode": "AmazonBedrockFoundationModels", "AttributeName": "servicename"}
    ]
    assert {"Type": "TERM_MATCH", "Field": "servicename", "Value": servicename} in fake.filters

    none = FakePricingClient(_fable_per_1k(servicename), attribute_values=[FABLE_SERVICENAME])
    assert fetch_rate_card(unmapped, REGION, client=none, now=T0) is None
    assert none.calls == 0, "no servicename, no get_products call"

    several = FakePricingClient(
        _fable_per_1k(servicename),
        attribute_values=[servicename, "Claude Sonnet 6 Preview (Amazon Bedrock Edition)"],
    )
    assert fetch_rate_card(unmapped, REGION, client=several, now=T0) is None
    assert several.calls == 0
