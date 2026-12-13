"""The harness's default model is the harness's own, and it is priced.

`resolve_model` has a default of its own, `DEFAULT_MODEL_ID`, and the shell variable
`ANTHROPIC_DEFAULT_OPUS_MODEL` is recorded by the provider-provenance code but
never used to choose a model. The id is a Bedrock inference-profile id
(`us.anthropic.claude-fable-5-1`); there is no dotted `claude-fable-5.1` id.

Fable 5.1's cache-read rate is 0.025x its input rate, not the 0.1x every other pinned model
derives, so its `RateCard`
carries the read rate explicitly - a card without one still derives.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.accounting import (
    BEDROCK_GLOBAL_RATES,
    BEDROCK_US_EAST_1_RATES,
    CACHE_READ_MULTIPLIER,
    RateCard,
    rate_card_for,
)

FABLE_5_1 = "us.anthropic.claude-fable-5-1"
#: The default model; Fable 5.1 keeps its cards.
DEFAULT = "us.anthropic.claude-fable-5-2"
PROJECT = Path(__file__).resolve().parent.parent.parent


def test_the_default_model_is_fable_5_2_regardless_of_the_shell() -> None:
    assert abx_harness.DEFAULT_MODEL_ID == DEFAULT
    shell = {"ANTHROPIC_DEFAULT_OPUS_MODEL": "us.anthropic.claude-opus-5"}
    assert abx_harness.resolve_model(None, env=shell) == (DEFAULT, None)
    assert abx_harness.resolve_model(None, env={}) == (DEFAULT, None)
    assert abx_harness.resolve_model("", env=shell) == (DEFAULT, None)


def test_an_explicit_model_still_wins_and_an_alias_is_still_refused() -> None:
    explicit = "us.anthropic.claude-opus-5"
    assert abx_harness.resolve_model(explicit, env={})[0] == explicit
    alias = f"{FABLE_5_1}[1m]"
    model, refusal = abx_harness.resolve_model(alias, env={})
    assert model == alias
    assert refusal and "CLI alias" in refusal and FABLE_5_1 in refusal
    assert abx_harness.resolve_model(alias, env={}, allow_cli_alias=True) == (alias, None)


def test_fable_5_1_is_priced_on_both_tables_with_its_own_cache_read_rate() -> None:
    card = rate_card_for(FABLE_5_1)
    assert card is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert (card.input_usd_per_mtok, card.output_usd_per_mtok) == (11.00, 55.00)
    assert card.cache_read_usd_per_mtok == pytest.approx(0.275)
    # The two write dimensions are still the derived ratios: 1.25x and 2x input.
    assert card.cache_write_5m_usd_per_mtok == pytest.approx(13.75)
    assert card.cache_write_1h_usd_per_mtok == pytest.approx(22.00)

    cross = rate_card_for("global.anthropic.claude-fable-5-1")
    assert cross is BEDROCK_GLOBAL_RATES["claude-fable-5-1"]
    assert (cross.input_usd_per_mtok, cross.output_usd_per_mtok) == (10.00, 50.00)
    assert cross.cache_read_usd_per_mtok == pytest.approx(0.25)
    assert cross.cache_write_5m_usd_per_mtok == pytest.approx(12.50)
    assert cross.cache_write_1h_usd_per_mtok == pytest.approx(20.00)

    # A card without an explicit read rate derives it, as every other model does.
    plain = RateCard(11.00, 55.00)
    assert plain.cache_read_usd_per_mtok == pytest.approx(11.00 * CACHE_READ_MULTIPLIER)
    assert plain.cache_read_usd_per_mtok == pytest.approx(1.10)
    # The override is the only difference; positional construction still works everywhere.
    assert RateCard(11.00, 55.00, cache_read_usd_per_mtok_override=0.275) == card


def _help(module: str) -> str:
    out = processes.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT,
    )
    return re.sub(r"\s+", " ", out.stdout)


@pytest.mark.parametrize(
    "module", ("autonomous_agent.harness.abx_harness", "autonomous_agent.harness.arm_run")
)
def test_every_help_text_names_the_default(module: str) -> None:
    text = _help(module)
    assert DEFAULT in text, f"{module} --help does not name the default model"
    # The old fallback is described as history, not as the default.
    assert "ANTHROPIC_DEFAULT_OPUS_MODEL" not in text.split(DEFAULT)[0].rsplit("--model", 1)[-1]


def test_the_example_toml_names_the_default() -> None:
    text = (PROJECT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert f'# default = "{DEFAULT}"' in text
