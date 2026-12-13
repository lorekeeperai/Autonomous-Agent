"""Pricing cache isolated from the tests.

A test that drives `abx_benchmark.main` makes `install_price_list_rates` read the
operator's price-list cache directory (git-ignored, written by a paid run's live Price List fetch,
present only in the main checkout) and install that card into the process-global registry, where a
later test's `rate_card_for(FABLE_5_1) is BEDROCK_US_EAST_1_RATES[...]` then fails. Two
pieces of module-global state, reached at call time - `bedrock_pricing.CACHE_DIR` and
`accounting._INSTALLED` - and one autouse fixture in the repository-root `conftest.py` redirects
the first to `tmp_path` and restores the second after every test, for `tests/` as well (the
`tests/unit/test_pricing_cache_isolated_everywhere.py` detector repeats these tests from there).

The tests below are written in the order that leaks: a driver installs a card, the *next* test
asserts the identity. They share one process and one module, so pytest runs them in file order.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from autonomous_agent.harness import accounting, bedrock_pricing
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import LorekeeperHealth
from autonomous_agent.harness.accounting import (
    BEDROCK_US_EAST_1_RATES,
    STATIC_TABLE_SOURCE,
    RateCard,
    install_rate_cards,
    rate_card_for,
    rate_source_for,
)
from autonomous_agent.harness.arm_canary import CanaryVerdict
from autonomous_agent.harness.arm_credentials import HorizonVerdict
from autonomous_agent.harness.bedrock_pricing import SERVICE_NAMES, FetchedRateCard, cache_path
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task

FABLE_5_1 = "us.anthropic.claude-fable-5-1"
#: The model the stubbed harness runs on with no `--model` - the default.
#: The driver tests write and read this card; the identity tests keep the 5.1 id.
DRIVEN = "us.anthropic.claude-fable-5-2"
DRIVEN_NAME = "claude-fable-5-2"
REGION = "us-east-1"
#: The source string of the card the driver test writes - unique to this module, so the assertion
#: that it was installed cannot be satisfied by any other card.
TEST_SOURCE = "price-list-api 2026-09-26 (AA-235 test card)"
#: Where the operator's cache really lives: the path `CACHE_DIR` resolves to when nothing patched it.
REAL_CACHE_DIR = Path(bedrock_pricing.__file__).resolve().parent / ".pricing-cache"


def _listing(directory: Path) -> tuple[tuple[str, int, int], ...]:
    """Name, size and mtime of every file under `directory`; empty when it does not exist."""
    if not directory.exists():
        return ()
    return tuple(
        sorted(
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in directory.iterdir()
            if p.is_file()
        )
    )


def _write_test_card(cache_dir: Path) -> Path:
    """A fresh Fable 5.1 card under `cache_dir`, distinguishable from the static table's."""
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


class _Spent(Exception):
    """Raised by the stand-in `run_arms`: every preflight let the run through to the first trial."""


def _drive_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`abx_benchmark.main` on arm `a` with `--skip-maven`, every pre-spend step stubbed the way
    `test_abx_benchmark._store_drive` stubs them, so the only real work `_run_task` does before
    `run_arms` raises is `install_price_list_rates` - which is the step under test."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    register_sample_task(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: "docker")
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    clean = CanaryVerdict(ok=True, readable=(), unreadable=("/x",), bwrap="failed: no userns")
    monkeypatch.setattr(abx_benchmark, "canary_preflight", lambda *a, **k: clean)
    closed = abx_benchmark.ImdsVerdict(
        options="closed",
        http_tokens="required",
        hop_limit=1,
        profile="profile 'lorekeeper'",
        probe="answers",
        probe_status="401",
        ok=True,
        detail="",
        measured=True,
        error="",
        instance_id="i-0test",
        region=REGION,
    )
    monkeypatch.setattr(abx_benchmark, "imds_preflight", lambda *a, **k: closed)
    horizon = HorizonVerdict(
        ok=True, horizon_s=28_800, now=datetime.now(UTC), sessions=(), short=()
    )
    monkeypatch.setattr(abx_benchmark, "credential_preflight", lambda *a, **k: horizon)
    for key, value in (("AWS_REGION", REGION), ("AA_ARM_IMAGE", "aa-arm:test")):
        monkeypatch.setenv(key, value)

    def never_probe(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"the store probe ran: {argv}")

    monkeypatch.setattr(abx_benchmark, "store_probe_runner", never_probe)

    def no_trial(*args: object, **kwargs: object) -> None:
        raise AssertionError("a trial ran")

    def spent(*args: object, **kwargs: object) -> None:
        raise _Spent

    monkeypatch.setattr(abx_benchmark, "run_trial", no_trial)
    monkeypatch.setattr(abx_benchmark, "run_arms", spent)
    with pytest.raises(_Spent):
        abx_benchmark.main(
            [
                "--tasks",
                SAMPLE_TASK.id,
                "--corpus",
                SAMPLE_TASK.corpus,
                "--arm",
                "a",
                "--layout",
                "mono",
                "--skip-maven",
                "--run-id",
                "t",
                "--report",
                str(tmp_path / "r.md"),
            ]
        )


def test_the_fixture_points_the_cache_at_tmp_path_and_never_at_the_checkout(
    tmp_path: Path,
) -> None:
    """Under the autouse fixture `CACHE_DIR` - and therefore `cache_path` with no explicit
    directory - resolves inside this test's `tmp_path`, not under the checkout's cache directory."""
    resolved = cache_path(FABLE_5_1, REGION).resolve()
    assert resolved.is_relative_to(tmp_path.resolve()), resolved
    assert not resolved.is_relative_to(REAL_CACHE_DIR), resolved
    assert Path(bedrock_pricing.CACHE_DIR).resolve().is_relative_to(tmp_path.resolve())


def test_a_driver_installs_the_cached_card_for_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The leaking order, first half: a card sits in the cache directory the
    process reads, a test drives `abx_benchmark.main`, and `install_price_list_rates` installs it -
    so within this test `rate_card_for` no longer returns the static table's object. The card is
    written under the fixture's directory; the checkout's real cache is untouched by the run."""
    before = _listing(REAL_CACHE_DIR)
    written = _write_test_card(Path(bedrock_pricing.CACHE_DIR))
    assert written.resolve().is_relative_to(tmp_path.resolve()), written

    _drive_main(tmp_path, monkeypatch)

    err = capsys.readouterr().err
    assert f"bedrock rates: {SERVICE_NAMES[DRIVEN_NAME]} {REGION} — {TEST_SOURCE}" in err, err
    installed = rate_card_for(DRIVEN)
    assert installed is not None
    assert installed is not BEDROCK_US_EAST_1_RATES[DRIVEN_NAME]
    assert installed.input_usd_per_mtok == 1.0
    assert rate_source_for(DRIVEN) == TEST_SOURCE
    assert _listing(REAL_CACHE_DIR) == before, "the checkout's real cache directory was touched"


def test_the_identity_holds_in_the_next_test_of_the_same_process() -> None:
    """The leaking order, second half: after the driver above, the registry is back
    to the static tables - the very assertion `test_model_default.py` makes."""
    assert rate_card_for(FABLE_5_1) is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_source_for(FABLE_5_1) == STATIC_TABLE_SOURCE
    assert rate_card_for("global.anthropic.claude-fable-5-1") is not None


def test_installed_rate_cards_scope_restores_the_registry() -> None:
    """A card installed before the scope is back after it, identity included; one installed
    inside - for a new key or replacing the outer one - is forgotten."""
    scope = getattr(accounting, "installed_rate_cards_scope", None)
    assert scope is not None, "accounting.installed_rate_cards_scope is missing"
    outer = RateCard(7.0, 70.0)
    install_rate_cards({"claude-opus-5": outer}, source="outer source")
    try:
        with scope():
            inner = RateCard(9.0, 90.0)
            install_rate_cards({"claude-opus-5": inner, "claude-haiku-4-5": inner}, source="inner")
            assert rate_card_for("claude-opus-5") is inner
            assert rate_source_for("claude-haiku-4-5") == "inner"
        assert rate_card_for("claude-opus-5") is outer
        assert rate_source_for("claude-opus-5") == "outer source"
        assert (
            rate_card_for("us.anthropic.claude-haiku-4-5")
            is BEDROCK_US_EAST_1_RATES["claude-haiku-4-5"]
        )
        assert rate_source_for("claude-haiku-4-5") == STATIC_TABLE_SOURCE
    finally:
        accounting.clear_installed_rate_cards()
