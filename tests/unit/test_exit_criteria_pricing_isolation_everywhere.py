"""Pricing isolation everywhere: the pricing-cache and
rate-registry isolation is defined once, in the repository-root `conftest.py`, and covers a
`tests/unit` driver of the stubbed harness; the detector
`tests/unit/test_pricing_cache_isolated_everywhere.py` asserts the identity from this suite; the
architecture document and the gotchas name the root conftest."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import bedrock_pricing
from autonomous_agent.harness.accounting import (
    STATIC_TABLE_SOURCE,
    rate_card_for,
    rate_source_for,
)
from autonomous_agent.harness.bedrock_pricing import SERVICE_NAMES, FetchedRateCard, cache_path
from tests.harness.autouse_fixtures_support import _autouse_fixtures
from tests.harness.test_harness_activity_events import _drive

PROJECT = Path(__file__).resolve().parents[2]
FABLE_5_1 = "us.anthropic.claude-fable-5-1"
#: The model the stubbed harness runs on with no `--model` - the default. The driver tests write and
#: read this card; the identity tests keep the 5.1 id.
DRIVEN = "us.anthropic.claude-fable-5-2"
DRIVEN_NAME = "claude-fable-5-2"
REGION = "us-east-1"
REAL_CACHE_DIR = Path(bedrock_pricing.__file__).resolve().parent / ".pricing-cache"
DOCS = (
    "docs/architecture.md",
    "docs/gotchas.md",
)


def _isolating(fixtures: dict[str, str]) -> list[str]:
    return [
        name
        for name, body in fixtures.items()
        if "CACHE_DIR" in body and "installed_rate_cards_scope" in body
    ]


def test_exit_criteria_pricing_isolation_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # (1) the repository-root conftest carries the autouse fixture naming both globals
    root = PROJECT / "conftest.py"
    assert root.exists(), "criterion 1: the repository-root conftest.py is missing"
    assert _isolating(
        _autouse_fixtures(root.read_text(encoding="utf-8"))
    ), "criterion 1: no autouse fixture in the root conftest names CACHE_DIR and the scope"

    # (2) from a tests/unit test the cache resolves under tmp_path, never under the checkout
    cache_dir = Path(bedrock_pricing.CACHE_DIR)
    assert cache_dir.resolve().is_relative_to(tmp_path.resolve()), f"criterion 2: {cache_dir}"
    assert not cache_dir.resolve().is_relative_to(REAL_CACHE_DIR), f"criterion 2: {cache_dir}"

    # (3) the stubbed harness, driven from tests/unit, prices at the card the fixture let it see
    #     and leaves the checkout's cache alone; the scope forgets the card after this test
    #     (the detector module asserts that half in the next test of its process)
    card = FetchedRateCard(
        input_usd_per_mtok=4.0,
        output_usd_per_mtok=8.0,
        cache_read_usd_per_mtok=0.4,
        cache_write_usd_per_mtok=5.0,
        servicename=SERVICE_NAMES[DRIVEN_NAME],
        region=REGION,
        fetched_at=datetime.now(UTC).isoformat(),
        source="price-list-api 2026-10-02 (AA-310 exit criteria)",
    )
    bedrock_pricing._write_cache(cache_path(DRIVEN, REGION, cache_dir), card)
    real_before = (
        sorted(p.name for p in REAL_CACHE_DIR.iterdir()) if REAL_CACHE_DIR.exists() else []
    )
    assert _drive(tmp_path / "harness", monkeypatch) == abx_benchmark.EXIT_OK
    assert "(AA-310 exit criteria)" in capsys.readouterr().err, "criterion 3: the card was not read"
    assert rate_card_for(DRIVEN).input_usd_per_mtok == 4.0, "criterion 3"
    real_after = sorted(p.name for p in REAL_CACHE_DIR.iterdir()) if REAL_CACHE_DIR.exists() else []
    assert real_after == real_before, "criterion 3: the checkout's cache was touched"

    # (4) the detector asserts the identity from this suite, in the order that failed
    detector = (PROJECT / "tests/unit/test_pricing_cache_isolated_everywhere.py").read_text(
        encoding="utf-8"
    )
    assert 'is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]' in detector, "criterion 4"
    assert "_drive(" in detector, "criterion 4: the detector drives the stubbed harness"
    assert rate_source_for is not None and STATIC_TABLE_SOURCE  # the names the detector uses

    # (5) the documents name the root conftest
    for doc in DOCS:
        text = (PROJECT / doc).read_text(encoding="utf-8")
        assert (
            "repository-root `conftest.py`" in text
        ), f"criterion 5: {doc} names the root conftest"
