"""*Partial-stream cost is an estimate*: a trial whose token record is a
`stream_accumulation` - an agent arm's timed-out or crashed partial stream - never journals
`bedrock_cost_usd`. The figure, priced at the arm's configured model's card
(`accounting.aggregate_cost_usd`) rather than at Opus 5's constants, lands in
`Trial.bedrock_cost_estimate_usd` with `pricing_basis` `stream_accumulation`; the report labels it an
estimate and keeps it out of every sum; a complete row is priced as a cost.

At a model's own card the same counters can read above or below the Opus 5 figure: Fable 5.1's
card reads cache at 0.025x input but writes it at 1.25x of a 2x input rate, and on a
write-heavy record the writes dominate. The tests below therefore assert the card's arithmetic and
that the estimate is not the Opus figure, never a direction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness.abx_harness import (
    ARM_NAMING,
    JOURNAL_NAME,
    PRICING_BASIS_ESTIMATE,
    Trial,
    record_bedrock_cost,
)
from autonomous_agent.harness.accounting import (
    CACHE_WRITE_1H_MULTIPLIER,
    STATIC_TABLE_SOURCE,
    TOKEN_SOURCE_STREAM_ACCUMULATION,
    Metrics,
    ModelUsage,
    RateCard,
    UnknownModelRate,
    Usage,
    aggregate_cost_usd,
    install_rate_cards,
    modelled_cost_usd,
    per_model_cost_usd,
    rate_card_for,
    rate_source_for,
    token_log_line,
)
from autonomous_agent.harness.arm_run import (
    EXIT_RERENDERED,
    RUN_META_NAME,
    _bedrock_cost,
    _bedrock_costs,
    _priced,
    _rerender,
)
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task

FABLE = "us.anthropic.claude-fable-5-1"
OPUS = "us.anthropic.claude-opus-5"
#: Arm A's accumulation counters as journalled, and what they read at Opus 5 rates.
ARM_A_COUNTERS = {
    "input_tokens": 10_936,
    "output_tokens": 1_276,
    "cache_read_tokens": 69_575_550,
    "cache_creation_tokens": 7_831_654,
}
RECORDED_OPUS_FIGURE = 92.2044
#: The same counters at Fable 5.1's static card (11.00 / 55.00, read 0.275, 5-minute write 13.75).
FABLE_ESTIMATE = 127.009
ESTIMATE_LABEL = "estimate: partial stream, not an aggregate"


def _accumulation(**overrides: Any) -> Usage:
    """A `stream_accumulation` record the way `parse_stream` publishes one when no terminal `result`
    event arrives: the four counters, `partial`, no per-model breakdown."""
    return Usage(
        input_tokens=ARM_A_COUNTERS["input_tokens"],
        output_tokens=ARM_A_COUNTERS["output_tokens"],
        cache_read_tokens=ARM_A_COUNTERS["cache_read_tokens"],
        cache_creation_tokens=ARM_A_COUNTERS["cache_creation_tokens"],
        partial=True,
        token_source=TOKEN_SOURCE_STREAM_ACCUMULATION,
        **overrides,
    )


def _card_arithmetic(usage: Usage, model_id: str, write_multiplier: float | None = None) -> float:
    """The four counters at `model_id`'s card, written out - what `aggregate_cost_usd` must equal."""
    card = rate_card_for(model_id)
    assert card is not None, model_id
    write = (
        card.cache_write_5m_usd_per_mtok
        if write_multiplier is None
        else card.input_usd_per_mtok * write_multiplier
    )
    return round(
        (
            card.input_usd_per_mtok * usage.input_tokens
            + card.cache_read_usd_per_mtok * usage.cache_read_tokens
            + write * usage.cache_creation_tokens
            + card.output_usd_per_mtok * usage.output_tokens
        )
        / 1_000_000,
        4,
    )


def _estimate_row(arm: str = "a", trial: int = 1, **usage: Any) -> Trial:
    """A timed-out agent arm the way `run_agent_arm` journals one: the salvaged stream's accumulation."""
    t = Trial(task_id="t", arm=arm, trial=trial, status="timeout", reason="exceeded 5400s")
    t.metrics.usage = _accumulation(**usage)
    t.metrics.wall_clock_s = 5451.6
    return t


def _complete_row(arm: str = "b", trial: int = 1) -> Trial:
    """An arm-B-shaped complete row: the result event's `modelUsage` named one model, so the row
    carries `models` and prices per model - the recorded arm-B counters."""
    usage = Usage(
        input_tokens=1_874,
        output_tokens=157_821,
        cache_read_tokens=18_994_085,
        cache_creation_tokens=1_063_295,
    )
    usage.models = [
        ModelUsage(
            model_id=FABLE,
            provider="bedrock",
            canonical_model="claude-fable-5-1",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
        )
    ]
    t = Trial(task_id="t", arm=arm, trial=trial, status="ok")
    t.metrics = Metrics(usage=usage, wall_clock_s=4909.0, cost_usd=25.9495)
    return t


def _frozen(t: Trial) -> str:
    return json.dumps(t.as_dict(), sort_keys=True)


def test_aggregate_cost_at_the_named_model() -> None:
    """The four flat counters at the named model's card - `rate_card_for`, so an installed card
    and the `global.` column both count; `UnknownModelRate` for an id with no card anywhere."""
    usage = _accumulation()
    fable = aggregate_cost_usd(usage, FABLE)
    assert fable == _card_arithmetic(usage, FABLE) == FABLE_ESTIMATE
    # The Opus 5 card reproduces `modelled_cost_usd`: one arithmetic, two cards, no second table.
    assert aggregate_cost_usd(usage, OPUS) == modelled_cost_usd(usage) == RECORDED_OPUS_FIGURE
    assert fable != RECORDED_OPUS_FIGURE
    # Every spelling of the id finds the same card; the `global.` prefix selects the Global column.
    assert aggregate_cost_usd(usage, "claude-fable-5-1") == fable
    cross_region = aggregate_cost_usd(
        usage, f"global.anthropic.{FABLE.removeprefix('us.anthropic.')}"
    )
    assert cross_region == _card_arithmetic(usage, "global.anthropic.claude-fable-5-1") < fable
    # A 1-hour-TTL run scales the card's **own** input rate, as `per_model_cost_usd` does.
    one_hour = aggregate_cost_usd(usage, FABLE, cache_write_multiplier=CACHE_WRITE_1H_MULTIPLIER)
    assert one_hour == _card_arithmetic(usage, FABLE, CACHE_WRITE_1H_MULTIPLIER) > fable
    # The per-model breakdown is not consulted: the flat counters are what this prices.
    with_models = _accumulation()
    with_models.models = [ModelUsage(model_id=OPUS, output_tokens=1)]
    assert aggregate_cost_usd(with_models, FABLE) == fable
    # A card the harness installed for the run is the one that prices (the root conftest restores).
    install_rate_cards({FABLE: RateCard(1.0, 2.0)}, source="price-list-api (test)")
    assert aggregate_cost_usd(usage, FABLE) == _card_arithmetic(usage, FABLE) < fable
    # No card anywhere: a refusal that names the id, never another model's figure.
    with pytest.raises(UnknownModelRate, match="claude-nova-9"):
        aggregate_cost_usd(usage, "us.anthropic.claude-nova-9")


def test_stream_accumulation_row_journals_an_estimate_not_a_cost() -> None:
    """`bedrock_cost_usd` stays None, the figure lands in `bedrock_cost_estimate_usd` at the named
    model's card, `pricing_basis` is `stream_accumulation` and `pricing_source` names the card; the
    field round-trips through the journal and a row without it loads with None."""
    assert PRICING_BASIS_ESTIMATE == TOKEN_SOURCE_STREAM_ACCUMULATION
    t = _estimate_row()
    assert (t.bedrock_cost_usd, t.bedrock_cost_estimate_usd, t.pricing_basis) == (None, None, "")

    record_bedrock_cost(t, model=FABLE)

    assert t.bedrock_cost_usd is None
    assert (
        t.bedrock_cost_estimate_usd == aggregate_cost_usd(t.metrics.usage, FABLE) == FABLE_ESTIMATE
    )
    assert t.bedrock_cost_estimate_usd != modelled_cost_usd(t.metrics.usage)
    assert t.pricing_basis == PRICING_BASIS_ESTIMATE
    assert t.pricing_source == rate_source_for(FABLE) == STATIC_TABLE_SOURCE
    assert t.bedrock_cost_usd_graph is None

    # The source names the card that priced it, not the static table by default: a Fable card
    # installed under its own source name is what the row says.
    install_rate_cards(
        {FABLE: RateCard(11.0, 55.0, cache_read_usd_per_mtok_override=0.275)},
        source="price-list-api (test, Fable 5.1)",
    )
    installed = _estimate_row()
    record_bedrock_cost(installed, model=FABLE)
    assert installed.pricing_source == "price-list-api (test, Fable 5.1)"
    assert (
        installed.bedrock_cost_estimate_usd == FABLE_ESTIMATE and installed.bedrock_cost_usd is None
    )

    # The row's own `models_configured` outranks the run's model, as it does on every other row.
    configured = _estimate_row(models_configured=[OPUS])
    record_bedrock_cost(configured, model=FABLE)
    assert configured.bedrock_cost_estimate_usd == RECORDED_OPUS_FIGURE
    assert (
        configured.bedrock_cost_usd is None and configured.pricing_basis == PRICING_BASIS_ESTIMATE
    )

    # No model named anywhere: the Opus-5 aggregate - still an estimate, never a cost.
    unnamed = _estimate_row()
    record_bedrock_cost(unnamed)
    assert unnamed.bedrock_cost_estimate_usd == modelled_cost_usd(unnamed.metrics.usage)
    assert (unnamed.bedrock_cost_usd, unnamed.pricing_source) == (None, STATIC_TABLE_SOURCE)
    assert unnamed.pricing_basis == PRICING_BASIS_ESTIMATE

    # No card for the named model: no figure on either field (never another model's); nothing
    # billed: the same. The basis still says what the record is.
    unknown = _estimate_row()
    record_bedrock_cost(unknown, model="us.anthropic.claude-nova-9")
    assert (unknown.bedrock_cost_usd, unknown.bedrock_cost_estimate_usd) == (None, None)
    assert unknown.pricing_basis == PRICING_BASIS_ESTIMATE
    empty = Trial(task_id="t", arm="a", trial=2, status="timeout")
    empty.metrics.usage = Usage(partial=True, token_source=TOKEN_SOURCE_STREAM_ACCUMULATION)
    record_bedrock_cost(empty, model=FABLE)
    assert (empty.bedrock_cost_usd, empty.bedrock_cost_estimate_usd) == (None, None)

    # The journal carries the field; a row without it loads with None.
    payload = json.loads(json.dumps(t.as_dict()))
    assert payload["bedrock_cost_usd"] is None
    assert payload["bedrock_cost_estimate_usd"] == FABLE_ESTIMATE
    back = Trial.from_dict(payload)
    assert (back.bedrock_cost_usd, back.bedrock_cost_estimate_usd) == (None, FABLE_ESTIMATE)
    assert (back.pricing_basis, back.pricing_source) == (
        PRICING_BASIS_ESTIMATE,
        STATIC_TABLE_SOURCE,
    )
    del payload["bedrock_cost_estimate_usd"]
    assert Trial.from_dict(payload).bedrock_cost_estimate_usd is None

    # The token log line says *not an aggregate*.
    line = token_log_line("t", "a", 1, t.metrics)
    assert "totals are not an aggregate" in line
    assert f"source {TOKEN_SOURCE_STREAM_ACCUMULATION}" in line


def test_exit_criteria_partial_stream_cost_is_an_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that the synthetic partial stream prices at the configured model with
    `bedrock_cost_usd` None and the estimate set; the report's cost cell says estimate and no sum,
    quotient or statistic reads it; a complete row is priced as a cost."""
    register_sample_task(monkeypatch)
    estimate, complete = _estimate_row(), _complete_row()
    record_bedrock_cost(estimate, model=FABLE)
    record_bedrock_cost(complete, model=FABLE)

    # The partial stream: an estimate at Fable 5.1's card, no cost.
    assert estimate.bedrock_cost_usd is None
    assert estimate.bedrock_cost_estimate_usd == aggregate_cost_usd(estimate.metrics.usage, FABLE)
    assert estimate.pricing_basis == PRICING_BASIS_ESTIMATE

    # The complete row: per-model at the static table, no basis beyond its own token source, no
    # estimate - and pricing it again
    # changes not a byte.
    assert complete.bedrock_cost_usd == per_model_cost_usd(complete.metrics.usage) > 0
    assert (complete.pricing_source, complete.pricing_basis) == (STATIC_TABLE_SOURCE, "")
    assert (complete.bedrock_cost_usd_graph, complete.bedrock_cost_estimate_usd) == (None, None)
    assert _bedrock_cost(complete) == (
        complete.bedrock_cost_usd,
        f"per-model; {STATIC_TABLE_SOURCE}",
    )
    assert _priced(complete) == complete.bedrock_cost_usd
    before = _frozen(complete)
    record_bedrock_cost(complete, model=FABLE)
    assert _frozen(complete) == before

    # The sums: the estimate row is unpriced to every aggregate the report computes.
    assert _priced(estimate) is None
    assert _bedrock_costs([estimate, complete]) == [complete.bedrock_cost_usd]
    usd, how = _bedrock_cost(estimate)
    assert usd is None and ESTIMATE_LABEL in how and STATIC_TABLE_SOURCE in how

    # The report, over a recorded run the way a re-render reads one - two rows per arm, so the
    # `## Trials and statistics` block (the per-trial table, the means) renders as well.
    second_estimate, second_complete = _estimate_row(trial=2), _complete_row(trial=2)
    record_bedrock_cost(second_estimate, model=FABLE)
    record_bedrock_cost(second_complete, model=FABLE)
    journalled = (estimate, second_estimate, complete, second_complete)
    run_dir = tmp_path / "recorded-run"
    run_dir.mkdir()
    (run_dir / JOURNAL_NAME).write_text(
        "".join(json.dumps(t.as_dict()) + "\n" for t in journalled), encoding="utf-8"
    )
    (run_dir / RUN_META_NAME).write_text(
        json.dumps(
            {
                "task": SAMPLE_TASK.id,
                "corpus": SAMPLE_CORPUS.name,
                "started_at": 1_790_000_000.0,
                "arm_naming": ARM_NAMING,
                "model": FABLE,
                "layout": "mono",
                "gate_enabled": False,
                "arms": ["a", "b"],
                "timeouts": {"a": 5400, "b": 5400},
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.md"
    assert _rerender(run_dir, report) == EXIT_RERENDERED
    capsys.readouterr()  # the printed report path stays off the test output
    body = report.read_text(encoding="utf-8")
    lines = body.splitlines()

    figure = estimate.bedrock_cost_estimate_usd
    assert figure is not None
    cell = f"~${figure:.4f} ({ESTIMATE_LABEL})"
    headline = next(ln for ln in lines if ln.startswith("| cost, Bedrock `us-east-1` list |"))
    assert cell in headline, headline
    assert f"**${complete.bedrock_cost_usd:.4f}**" in headline, headline
    # The B ÷ A quotient is not computed from an estimate: its cell is the blank, not a multiple.
    assert headline.rstrip().endswith("| — |"), headline
    # Never rendered as a cost anywhere in the document.
    assert f"**${figure:.4f}**" not in body
    assert f"| ${figure:.4f} " not in body and f"| ${figure:.4f}|" not in body
    # The per-trial table's `Bedrock $` cell carries the label too; arm B's is a plain figure.
    a_row = next(ln for ln in lines if ln.startswith("| `a1` |"))
    b_row = next(ln for ln in lines if ln.startswith("| `b1` |"))
    assert ESTIMATE_LABEL in a_row and f"~${figure:,.4f}" in a_row, a_row
    assert f"${complete.bedrock_cost_usd:,.4f}" in b_row and ESTIMATE_LABEL not in b_row, b_row
    # No statistic reads the estimate: arm A's mean is the blank, arm B's is its own figure.
    mean = next(ln for ln in lines if ln.startswith("| Bedrock $, mean |"))
    assert mean == f"| Bedrock $, mean | — | ${complete.bedrock_cost_usd:,.4f} |", mean
    # The rate note names the basis for what it is.
    assert (
        "`stream_accumulation` (a partial stream: an estimate, not an aggregate, and in no sum)"
        in body
    )
