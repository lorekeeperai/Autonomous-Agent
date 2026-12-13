"""Checks that the pricing cache is isolated from the tests."""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import accounting, bedrock_pricing
from autonomous_agent.harness.accounting import (
    BEDROCK_US_EAST_1_RATES,
    STATIC_TABLE_SOURCE,
    RateCard,
    install_rate_cards,
    rate_card_for,
    rate_source_for,
)
from autonomous_agent.harness.bedrock_pricing import cache_path
from tests.harness.autouse_fixtures_support import _autouse_fixtures

FABLE_5_1 = "us.anthropic.claude-fable-5-1"
TESTS_DIR = Path(__file__).resolve().parent
PROJECT = TESTS_DIR.parent.parent
REAL_CACHE_DIR = Path(bedrock_pricing.__file__).resolve().parent / ".pricing-cache"


def test_exit_criteria_pricing_cache_isolated(tmp_path: Path) -> None:
    # (1) one autouse fixture names both globals — in the repository-root conftest, so it covers
    #     every suite of the checkout; this suite's conftest does not define it
    conftest = PROJECT / "conftest.py"
    assert conftest.exists(), "criterion 1: the repository-root conftest.py is missing"
    fixtures = _autouse_fixtures(conftest.read_text(encoding="utf-8"))
    isolating = [
        name
        for name, body in fixtures.items()
        if "CACHE_DIR" in body and "installed_rate_cards_scope" in body
    ]
    assert isolating, f"criterion 1: no autouse fixture names CACHE_DIR and the scope: {fixtures}"
    local = _autouse_fixtures((TESTS_DIR / "conftest.py").read_text(encoding="utf-8"))
    assert not [
        name
        for name, body in local.items()
        if "CACHE_DIR" in body and "installed_rate_cards_scope" in body
    ], "criterion 1: the suite's own conftest.py still defines the pricing fixture"

    # (2) under that fixture the cache resolves inside tmp_path and never under the checkout
    resolved = cache_path(FABLE_5_1, "us-east-1").resolve()
    assert resolved.is_relative_to(tmp_path.resolve()), f"criterion 2: {resolved}"
    assert not resolved.is_relative_to(REAL_CACHE_DIR), f"criterion 2: {resolved}"

    # (3) a card installed inside the scope is gone after it; the static table's object is back
    with accounting.installed_rate_cards_scope():
        install_rate_cards({FABLE_5_1: RateCard(1.0, 2.0)}, source="criterion 3")
        assert rate_card_for(FABLE_5_1) is not BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_card_for(FABLE_5_1) is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"], "criterion 3"
    assert rate_source_for(FABLE_5_1) == STATIC_TABLE_SOURCE, "criterion 3"

    # (4) the gotchas name the scope
    gotchas = (PROJECT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "installed_rate_cards_scope" in gotchas, "criterion 4: docs/gotchas.md names the scope"

    # (5) the identity test still asserts identity
    model_default = (PROJECT / "tests" / "harness" / "test_model_default.py").read_text(
        encoding="utf-8"
    )
    assert 'is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]' in model_default, "criterion 5"

    # (6) the detector exists in the other suite too: a `tests/unit` driver installs a card, the
    #     next test asserts the identity
    detector = PROJECT / "tests/unit/test_pricing_cache_isolated_everywhere.py"
    assert detector.exists(), "criterion 6: tests/unit/test_pricing_cache_isolated_everywhere.py"
    text = detector.read_text(encoding="utf-8")
    assert 'is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]' in text, "criterion 6"
    assert "_drive(" in text, "criterion 6: the detector drives the stubbed harness"
