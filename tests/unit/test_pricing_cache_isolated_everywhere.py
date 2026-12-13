"""Pricing isolation everywhere: the detector, from the other suite.

A test under `tests/unit/` that drives the stubbed harness is outside the autouse fixtures of any
other test directory's conftest; without isolation `install_price_list_rates` would read the
operator's git-ignored `.pricing-cache/` card and install it for the rest of the process (a run
over several test directories runs `tests/` first). The pricing isolation lives in the
repository-root `conftest.py`, so it covers this module too. The tests below are ordered: a card
is installed, the *next* test asserts the identity. They share one process and one module, so
pytest runs them in file order.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import bedrock_pricing
from autonomous_agent.harness.accounting import (
    BEDROCK_US_EAST_1_RATES,
    STATIC_TABLE_SOURCE,
    RateCard,
    install_rate_cards,
    rate_card_for,
    rate_source_for,
)
from autonomous_agent.harness.bedrock_pricing import SERVICE_NAMES, FetchedRateCard, cache_path
from tests.harness.test_harness_activity_events import _drive

FABLE_5_1 = "us.anthropic.claude-fable-5-1"
#: The model the stubbed harness runs on with no `--model` - the default, Fable 5.2.
#: The driver tests write and read this card; the identity tests keep the 5.1 id.
DRIVEN = "us.anthropic.claude-fable-5-2"
DRIVEN_NAME = "claude-fable-5-2"
REGION = "us-east-1"
#: Unique to this module, so the assertion that the harness installed it cannot be met by any other card.
TEST_SOURCE = "price-list-api 2026-10-02 (AA-310 test card)"
#: Where the operator's cache really lives: what `CACHE_DIR` resolves to when nothing patched it.
REAL_CACHE_DIR = Path(bedrock_pricing.__file__).resolve().parent / ".pricing-cache"


def _listing(directory: Path) -> tuple[tuple[str, int, int], ...]:
    if not directory.exists():
        return ()
    return tuple(
        sorted(
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in directory.iterdir()
            if p.is_file()
        )
    )


def _assert_cache_dir_is_the_fixtures(tmp_path: Path) -> Path:
    """The guard before any write: `CACHE_DIR` must already be this test's directory, never the
    checkout's — a failing guard fails the test before a byte is written anywhere real."""
    cache_dir = Path(bedrock_pricing.CACHE_DIR)
    assert cache_dir.resolve().is_relative_to(tmp_path.resolve()), cache_dir
    assert not cache_dir.resolve().is_relative_to(REAL_CACHE_DIR), cache_dir
    return cache_dir


def _write_test_card(cache_dir: Path) -> Path:
    card = FetchedRateCard(
        input_usd_per_mtok=1.0,
        output_usd_per_mtok=2.0,
        cache_read_usd_per_mtok=0.1,
        cache_write_usd_per_mtok=3.0,
        servicename=SERVICE_NAMES[DRIVEN_NAME],
        region=REGION,
        fetched_at=datetime.now(UTC).isoformat(),
        source=TEST_SOURCE,
    )
    path = cache_path(DRIVEN, REGION, cache_dir)
    bedrock_pricing._write_cache(path, card)
    return path


def test_the_cache_dir_is_redirected_for_a_unit_test(tmp_path: Path) -> None:
    """Under the root fixture `CACHE_DIR` — and so `cache_path` with no explicit directory —
    resolves inside this test's `tmp_path` from `tests/unit/` as well, never under the checkout."""
    resolved = cache_path(FABLE_5_1, REGION).resolve()
    assert resolved.is_relative_to(tmp_path.resolve()), resolved
    assert not resolved.is_relative_to(REAL_CACHE_DIR), resolved
    _assert_cache_dir_is_the_fixtures(tmp_path)


def test_a_card_installed_here_is_visible_here() -> None:
    """First half of the order: a test installs a card and sees it."""
    install_rate_cards({FABLE_5_1: RateCard(1.0, 2.0)}, source=TEST_SOURCE)
    assert rate_card_for(FABLE_5_1) is not BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_source_for(FABLE_5_1) == TEST_SOURCE


def test_the_identity_holds_in_the_next_test_of_the_same_process() -> None:
    """Second half: the next test of the process reads the static table's own object again — the
    assertion `tests/harness/test_model_default.py` makes, here from `tests/unit/`."""
    assert rate_card_for(FABLE_5_1) is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_source_for(FABLE_5_1) == STATIC_TABLE_SOURCE


def test_the_stubbed_harness_from_a_unit_test_reads_only_the_fixtures_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A driver of `abx_benchmark.main` in `tests/unit/`. The card it prices
    with is the one under the fixture's directory (written here), never the checkout's; the real
    cache directory is not touched."""
    before = _listing(REAL_CACHE_DIR)
    cache_dir = _assert_cache_dir_is_the_fixtures(tmp_path)
    written = _write_test_card(cache_dir)
    assert written.resolve().is_relative_to(tmp_path.resolve()), written

    assert _drive(tmp_path / "harness", monkeypatch) == abx_benchmark.EXIT_OK

    err = capsys.readouterr().err
    assert f"bedrock rates: {SERVICE_NAMES[DRIVEN_NAME]} {REGION} — {TEST_SOURCE}" in err, err
    installed = rate_card_for(DRIVEN)
    assert installed is not BEDROCK_US_EAST_1_RATES[DRIVEN_NAME]
    assert installed.input_usd_per_mtok == 1.0
    assert rate_source_for(DRIVEN) == TEST_SOURCE
    assert _listing(REAL_CACHE_DIR) == before, "the checkout's real cache directory was touched"


def test_the_identity_holds_after_the_harness_ran_in_the_previous_test() -> None:
    """After a `tests/unit` driver, the registry is back to the static tables for every later
    test — including those of the test directories that run after this suite.
    """
    assert rate_card_for(FABLE_5_1) is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_source_for(FABLE_5_1) == STATIC_TABLE_SOURCE
