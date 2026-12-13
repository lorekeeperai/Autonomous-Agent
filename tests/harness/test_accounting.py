"""Tests for the accounting, which every other number depends on.

These are not tests of the pipeline. They pin the two mistakes that would make
the whole report decorative while still producing plausible-looking figures.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from autonomous_agent.harness import accounting
from autonomous_agent.harness.accounting import (
    ANTHROPIC_FIRST_PARTY_CACHE_READ_USD_PER_MTOK,
    ANTHROPIC_FIRST_PARTY_CACHE_WRITE_5M_USD_PER_MTOK,
    ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK,
    ANTHROPIC_FIRST_PARTY_OUTPUT_USD_PER_MTOK,
    BASE_RATE_CONTEXT_TIERS,
    BEDROCK_GLOBAL_INPUT_USD_PER_MTOK,
    BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK,
    BEDROCK_GLOBAL_RATES,
    BEDROCK_IN_REGION_PREMIUM,
    BEDROCK_US_EAST_1_RATES,
    CACHE_READ_MULTIPLIER,
    CACHE_READ_USD_PER_MTOK,
    CACHE_WRITE_1H_MULTIPLIER,
    CACHE_WRITE_5M_MULTIPLIER,
    CACHE_WRITE_5M_USD_PER_MTOK,
    INPUT_USD_PER_MTOK,
    OUTPUT_USD_PER_MTOK,
    TOKEN_SOURCE_GRAPH,
    TOKEN_SOURCE_ROLE_HARVEST,
    TOKEN_SOURCE_STREAM_ACCUMULATION,
    TOKEN_SOURCE_UNRECORDED,
    Metrics,
    ModelUsage,
    UnknownModelRate,
    Usage,
    attribute_to_configured_model,
    first_party_cost_usd,
    modelled_cost_usd,
    parse_stream,
    per_model_cost_usd,
    rate_card_for,
    token_log_line,
    usage_by_role,
    usage_from_graph_result,
    usage_with_counters,
)
from tests.harness.recorded_runs import (
    MEASUREMENTS,
    measure,
    pinned_run,
    sweep,
    sweep_journal_rows,
    sweep_streams,
)

#: The recorded runs whose exact figures these tests quote, frozen by id. A pinned read of one
#: this checkout does not hold skips as a missing fixture (`recorded_runs.pinned_run`).
GEN3 = ("s3-local-validation-v1-fixed",)
GEN4 = ("gen4-local-validation-v1",)
GEN5 = ("gen5-local-validation-v1",)


def _line(**payload: object) -> str:
    return json.dumps(payload)


def _flat_cost(usage: Usage) -> float:
    """The flat model: every input token at the base rate, cache included.

    Kept as an independent expression rather than a call into ``accounting`` so
    the no-regression test below compares two implementations, not one to itself.
    """
    return round(
        usage.total_input_tokens / 1_000_000 * INPUT_USD_PER_MTOK
        + usage.output_tokens / 1_000_000 * OUTPUT_USD_PER_MTOK,
        4,
    )


def _recorded(arm: str) -> list[Metrics]:
    """The completed trials of one arm of the GEN3 run, as recorded.

    Raw-JSON read of an archived run: `"a"`/`"b"` here are the ids of the grounded agent and the
    pipeline *as stored on disk* in that run (arms B and X in the current vocabulary).

    The read goes through `recorded_runs.pinned_run`, which is what skips when this checkout
    lacks the run; the filter is the on-disk arm letter and `status == "ok"`.
    """
    out = [
        Metrics.from_dict(row.payload["metrics"])
        for row in pinned_run(GEN3[0]).journal_rows()
        if row.arm_on_disk == arm and row.status == "ok"
    ]
    assert out, f"no ok arm-{arm} trials found in {GEN3[0]}"
    return out


def test_cache_creation_is_counted_as_input() -> None:
    """The trap: input_tokens alone understates input by orders of magnitude.

    One call can report input_tokens 2 against cache_creation 47896. Tool schemas
    land in cache creation, so an arm with more tools looks free if cache is excluded.
    """
    usage = Usage(
        input_tokens=2, cache_creation_tokens=47896, cache_read_tokens=1000, output_tokens=500
    )
    assert usage.total_input_tokens == 2 + 47896 + 1000
    assert usage.billed_tokens == 2 + 47896 + 1000 + 500
    # The naive figure, kept explicit so its wrongness is visible.
    assert usage.input_tokens == 2


def test_result_event_replaces_streamed_usage() -> None:
    """The terminal result event is authoritative and must overwrite, not add."""
    stream = [
        _line(type="assistant", message={"content": [], "usage": {"input_tokens": 5}}),
        _line(type="assistant", message={"content": [], "usage": {"input_tokens": 7}}),
        _line(
            type="result",
            total_cost_usd=1.2345678,
            num_turns=9,
            modelUsage={
                "m1": {
                    "inputTokens": 100,
                    "outputTokens": 20,
                    "cacheReadInputTokens": 300,
                    "cacheCreationInputTokens": 400,
                },
            },
        ),
    ]
    m = parse_stream(stream)
    assert m.usage.input_tokens == 100, "streamed 5+7 must be replaced, not added to"
    assert m.usage.cache_creation_tokens == 400
    assert m.usage.billed_tokens == 100 + 400 + 300 + 20
    assert m.cost_usd == 1.2346, "provider cost is taken verbatim, rounded to 4dp"
    assert m.turns == 9, "result event's turn count wins over counted messages"


def test_falls_back_to_usage_block_when_modelusage_absent() -> None:
    stream = [
        _line(
            type="result",
            usage={
                "input_tokens": 11,
                "output_tokens": 2,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 4,
            },
        ),
    ]
    m = parse_stream(stream)
    assert m.usage.billed_tokens == 11 + 4 + 3 + 2
    # ...and it is a floor, not a total. This block can report 54 input tokens against
    # `modelUsage`'s 658 and 12,606 output against 12,628, while its two *cache* figures
    # match the aggregate exactly. A view that agrees with the truth on some fields and
    # not others is worse to trust silently than one that is simply wrong, so the
    # fallback marks itself.
    assert m.usage.partial is True, "the result event's own usage block is not an aggregate"
    assert m.usage.models == [], "this shape carries no model id, so nothing may be claimed"


def test_denied_tool_calls_are_counted_separately_from_executed() -> None:
    """A refused capability must not read as one that was never attempted."""
    stream = [
        _line(
            type="assistant",
            message={
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "mcp__lorekeeper__search_code"},
                    {"type": "tool_use", "id": "t2", "name": "mcp__lorekeeper__get_component"},
                ]
            },
        ),
        _line(
            type="user",
            message={
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": '{"results": []}'},
                    {"type": "tool_result", "tool_use_id": "t2", "content": '{"error": {}}'},
                ]
            },
        ),
        _line(type="result", permission_denials=[{"tool": "Bash"}, {"tool": "Bash"}]),
    ]
    m = parse_stream(stream)
    assert m.tool_calls == 2
    assert m.mcp_calls_executed == 1
    assert m.mcp_calls_failed == 1, "an in-band error payload counts as failed, not executed"
    assert m.denied_tool_calls == 2


def test_the_advertised_lorekeeper_tools_are_counted_from_the_init_event() -> None:
    """The init event is the arbiter for the grounded arm's ambiguous zero.

    Zero executed Lorekeeper calls has two readings — the arm ignored the server, or the server
    never connected — and only the stream's own advertisement can separate them. Counted from
    what the CLI actually offered, never from configuration: a configured server that failed to
    connect advertises nothing.
    """
    grounded = _line(
        type="system",
        subtype="init",
        tools=["Bash", "Read", "mcp__lorekeeper__search_code", "mcp__lorekeeper__get_component"],
        mcp_servers=[{"name": "lorekeeper", "status": "connected"}],
    )
    assert parse_stream([grounded]).mcp_tools_advertised == 2
    bare = _line(type="system", subtype="init", tools=["Bash", "Read"])
    assert parse_stream([bare]).mcp_tools_advertised == 0, "a measured zero, not an absence"


def test_a_stream_with_no_init_event_cannot_say_what_was_advertised() -> None:
    """`None`, never 0: an unmeasured advertisement must not read as "never connected"."""
    assert parse_stream([_line(type="result", total_cost_usd=1.0)]).mcp_tools_advertised is None
    assert Metrics.from_dict({}).mcp_tools_advertised is None, "old journals cannot say"
    back = Metrics.from_dict(Metrics(mcp_tools_advertised=10).as_dict())
    assert back.mcp_tools_advertised == 10, "a recorded count survives the round-trip"


def test_arm_x_usage_is_marked_partial() -> None:
    """Arm X must never present a floor as a total."""
    u = Usage(input_tokens=1000, output_tokens=100, partial=True, unaccounted_invocations=8)
    d = u.as_dict()
    assert d["partial"] is True
    assert d["unaccounted_invocations"] == 8


def test_arm_x_has_no_provider_cost_field() -> None:
    """cost_usd stays None for arm X rather than holding a modelled number."""
    m = Metrics()
    assert m.cost_usd is None
    assert m.as_dict()["cost_usd"] is None


def test_metrics_round_trip_through_the_journal_form() -> None:
    """as_dict injects derived keys; from_dict must filter them or resume breaks."""
    m = Metrics(wall_clock_s=12.34, cost_usd=0.5, tool_calls=3, developer_invocations=4)
    m.usage = Usage(input_tokens=10, output_tokens=2, cache_read_tokens=1, cache_creation_tokens=3)
    payload = m.as_dict()
    assert "billed_tokens" in payload["usage"], "derived key is present on disk"
    back = Metrics.from_dict(payload)
    assert back.usage.billed_tokens == m.usage.billed_tokens
    assert back.developer_invocations == 4
    assert back.cost_usd == 0.5


def test_the_fan_out_setting_round_trips_and_absent_is_not_off() -> None:
    """`fan_out_developers` is the configuration a figure has to be quoted with.

    Same three-valued discipline as `implement_code`, and for the same reason: `None` is "arm B,
    which has no such switch, or a journal row without this field", and it is not the
    same claim as `False`. A journal row that cannot say which way the setting was set must not
    read as a control.
    """
    assert Metrics().fan_out_developers is None, "arm B and old journals cannot say"
    for value in (True, False):
        back = Metrics.from_dict(Metrics(fan_out_developers=value).as_dict())
        assert back.fan_out_developers is value
    assert Metrics.from_dict({}).fan_out_developers is None, "absent is not False"


def test_summarise_reads_a_completed_trial() -> None:
    """`summarise` only touches score fields for trials with status ok.

    A dry run journals `blocked`, which leaves `rows` empty and the field access unevaluated,
    so the summary path is exercised here with a completed trial: `trials.json` is written
    without an `AttributeError` on a score field.
    """
    from autonomous_agent.harness.abx_harness import Trial, summarise
    from autonomous_agent.harness.scoring import Score

    ok = Trial(task_id="t", arm="b", trial=1, status="ok")
    ok.metrics.cost_usd = 1.5
    ok.metrics.usage.input_tokens = 100
    ok.score = Score(invariants={"x": True}, gate_ran=True, regressions=[])
    broke = Trial(task_id="t", arm="x", trial=1, status="ok")
    broke.score = Score(invariants={"x": False}, gate_ran=True, regressions=["C#t"])

    out = summarise([ok, broke, Trial(task_id="t", arm="b", trial=2, status="blocked")])

    assert out["b"]["trials"] == 1, "a blocked trial is not a sample"
    assert out["b"]["cost_usd_total"] == 1.5
    assert out["b"]["invariant_held"] == "1/1"
    assert out["b"]["gate_passed"] == "1/1", "gate_ran and nothing regressed"
    assert out["x"]["gate_passed"] == "0/1", "a regression is not a pass"
    assert out["x"]["invariant_held"] == "0/1"


# --- the modelled cost, which only arm X needs -------------------------------
#
# Arm B's cost is provider-computed and prices cache reads and writes at their
# separate rates. Arm X's is arithmetic here, so the arithmetic has to have the
# same *shape* or the headline ratio compares a cache-aware number against a
# cache-blind one. These tests pin that shape.


def test_zero_cache_tokens_reproduces_the_flat_model_exactly() -> None:
    """With no cache activity the cache-aware model and the flat model agree.

    They are the same arithmetic: every multiplier applies to a zero.
    """
    usage = Usage(input_tokens=2_606_273, output_tokens=98_418)
    assert usage.cache_read_tokens == 0 and usage.cache_creation_tokens == 0
    assert modelled_cost_usd(usage) == _flat_cost(usage)
    # b2's recorded tokens. The dollar figure is derived from the constants rather than
    # hardcoded: it tracks the price list while the *token counts* do not.
    expected = round(
        (usage.input_tokens * INPUT_USD_PER_MTOK + usage.output_tokens * OUTPUT_USD_PER_MTOK)
        / 1_000_000,
        4,
    )
    assert modelled_cost_usd(usage) == expected


def test_recorded_arm_x_trials_read_zero_cache_so_their_figures_stand() -> None:
    """Verified against the run on disk, not asserted from the prose.

    The recorded arm-X rows carry zero cache counters, and the rows are silent about whether
    that zero is a measurement (they carry no `cache_unmeasured`). What this test pins is the
    arithmetic that depends on those zeroes: cache-aware and flat pricing agree on them.
    """
    trials = _recorded("b")  # "b" is the pipeline's id on disk in this archived run (arm X)
    assert len(trials) == 5
    for m in trials:
        assert m.usage.cache_read_tokens == 0, "an arm-X trial read cache; re-check the report"
        assert m.usage.cache_creation_tokens == 0
        assert m.usage.cache_unmeasured is False, (
            "these rows predate the flag, so they default to False - which is exactly why a "
            "future run must set it rather than leaving a zero to be read as a finding"
        )
    # The *tokens* are what the run recorded; the dollar figure is a model over them and
    # tracks the price list. Asserting the token totals plus a recomputation keeps the
    # invariant that matters - cache-aware and flat pricing agree while cache activity is
    # zero - without pinning a dollar amount that legitimately tracks the price list.
    assert sum(m.usage.total_input_tokens for m in trials) == 16_474_975
    assert sum(m.usage.output_tokens for m in trials) == 555_534
    total = round(sum(modelled_cost_usd(m.usage) for m in trials), 2)
    assert total == round(sum(_flat_cost(m.usage) for m in trials), 2)
    assert total == 105.89, "Bedrock us-east-1 Standard; see test_bedrock_pricing.py"


def test_the_model_reproduces_arm_bs_provider_computed_cost() -> None:
    """The multipliers' calibration, measured rather than cited.

    Arm B's trials are cache-heavy (403k-1,249k reads each), so pricing *its* recorded
    tokens and landing on the CLI's own figure is the strongest available evidence that
    the cache dimensions are right. The flat model overstates the same trials by
    3.9-5.2x - the error arm X's figure would inherit the moment its cache reads stop
    being zero.

    What this does **not** show is that arm B's number is an invoice. It is the agent
    CLI's own arithmetic on Anthropic's first-party list, and it reproduces here to 4dp
    *because* both are that same list - not because a provider charged it. See
    `test_arm_bs_recorded_cost_is_a_first_party_model_not_a_bedrock_invoice`.
    """
    trials = _recorded("a")  # "a" is the grounded agent's id on disk in this archived run (arm B)
    assert len(trials) == 5
    for m in trials:
        assert m.cost_usd is not None
        assert m.usage.cache_read_tokens > 0, "this test is only meaningful on a cache-heavy arm"
        u = m.usage
        modelled = round(
            (
                ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK
                * (
                    u.input_tokens
                    + u.cache_read_tokens * CACHE_READ_MULTIPLIER
                    + u.cache_creation_tokens * CACHE_WRITE_5M_MULTIPLIER
                )
                + ANTHROPIC_FIRST_PARTY_OUTPUT_USD_PER_MTOK * u.output_tokens
            )
            / 1_000_000,
            4,
        )
        assert modelled == pytest.approx(
            m.cost_usd, rel=1e-4
        ), "cache-aware pricing must track the CLI's figure"
        assert _flat_cost(m.usage) > m.cost_usd * 3, "the flat model is cache-blind, as documented"


def test_nothing_forces_arm_b_onto_bedrock_any_more() -> None:
    """Provider routing belongs to the operator's install: no helper forces a provider on an arm.

    The like-for-like cost claim rests on `modelled_spend`, which prices BOTH arms on the Bedrock
    list from recorded token counts, which no environment variable can move. The absence is
    pinned so a scrubbing helper cannot pin a provider the settings then contradict.
    """
    from autonomous_agent.harness import abx_harness

    # `arm_a_env` / `_ARM_A_ENV_KEYS` are the names such helpers would carry; the pins keep those
    # exact strings.
    assert not hasattr(abx_harness, "arm_a_env")
    assert not hasattr(abx_harness, "_ARM_A_ENV_KEYS")


def test_every_bedrock_dimension_is_the_same_premium_over_first_party() -> None:
    """Uniform premium, which is why the *ratio* cannot be moved by picking a list.

    Bedrock in-region charges 1.10x first-party on input, output, cache read and cache
    write alike. A future price list that broke this uniformity would make the choice of
    list matter to the headline ratio, and that is a change worth failing a test over
    rather than absorbing silently.
    """
    assert BEDROCK_IN_REGION_PREMIUM == 1.1
    for bedrock, first_party in (
        (INPUT_USD_PER_MTOK, ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK),
        (OUTPUT_USD_PER_MTOK, ANTHROPIC_FIRST_PARTY_OUTPUT_USD_PER_MTOK),
        (CACHE_READ_USD_PER_MTOK, ANTHROPIC_FIRST_PARTY_CACHE_READ_USD_PER_MTOK),
        (CACHE_WRITE_5M_USD_PER_MTOK, ANTHROPIC_FIRST_PARTY_CACHE_WRITE_5M_USD_PER_MTOK),
    ):
        assert bedrock / first_party == pytest.approx(BEDROCK_IN_REGION_PREMIUM)

    # And the "Standard, Global" column *is* the first-party list, so a run on a
    # `global.` profile would need no separate constant set at all.
    assert BEDROCK_GLOBAL_INPUT_USD_PER_MTOK == ANTHROPIC_FIRST_PARTY_INPUT_USD_PER_MTOK
    assert BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK == ANTHROPIC_FIRST_PARTY_OUTPUT_USD_PER_MTOK


def test_arm_bs_recorded_cost_is_a_first_party_model_not_a_bedrock_invoice() -> None:
    """`cost_usd` is the CLI's arithmetic on the list the arm did not run against.

    Exact to 4dp against `first_party_cost_usd`, which is what identifies it as a model
    rather than a charge: an invoice from a metered provider would not land on another
    vendor's list price to the cent, five times out of five.
    """
    trials = _recorded("a")
    for m in trials:
        assert m.cost_usd == first_party_cost_usd(m.usage), "the CLI prices on first-party"
        assert modelled_cost_usd(m.usage) == pytest.approx(
            m.cost_usd * BEDROCK_IN_REGION_PREMIUM, rel=1e-4
        ), "on the list it actually ran against, arm B costs 10% more than it recorded"


def test_the_cost_ratio_is_identical_on_either_list_and_only_mixing_moves_it() -> None:
    """One price list for both arms, expressed as arithmetic rather than prose.

    18.0x is the ratio on Anthropic's list *and* on Bedrock's, because the premium is
    uniform. 19.8x is a Bedrock-priced arm X over a first-party-priced arm B - the one
    combination that measures the price list instead of the pipeline. This test fails if
    anyone introduces the mix.
    """
    a, b = _recorded("a"), _recorded("b")  # the on-disk ids of this archived run: arms B and X
    a_first, b_first = (sum(first_party_cost_usd(m.usage) for m in arm) for arm in (a, b))
    a_bedrock, b_bedrock = (sum(modelled_cost_usd(m.usage) for m in arm) for arm in (a, b))

    assert round(b_first / a_first, 1) == 18.0, "both arms on Anthropic's list"
    assert round(b_bedrock / a_bedrock, 1) == 18.0, "both arms on Bedrock's list"
    assert b_first / a_first == pytest.approx(b_bedrock / a_bedrock, rel=1e-6)

    # The mixed pairing, named so its number is documented as an artefact and not
    # mistaken for a finding.
    assert round(b_bedrock / sum(m.cost_usd or 0 for m in a), 1) == 19.8

    # The absolute totals the report quotes, both on Bedrock's list.
    assert round(a_bedrock, 2) == 5.89
    assert round(b_bedrock, 2) == 105.89


def test_cache_reads_reduce_the_total() -> None:
    """A cache read is a fraction of an uncached input token, so it must cost less."""
    uncached = Usage(input_tokens=1_000_000, output_tokens=0)
    cached = Usage(input_tokens=0, cache_read_tokens=1_000_000, output_tokens=0)
    assert cached.total_input_tokens == uncached.total_input_tokens, "same tokens, both arms"
    assert modelled_cost_usd(cached) < modelled_cost_usd(uncached)
    assert modelled_cost_usd(cached) == round(INPUT_USD_PER_MTOK * CACHE_READ_MULTIPLIER, 4)


def test_cache_writes_increase_the_total() -> None:
    """A write is a premium over the base rate, and the 1-hour TTL is dearer still."""
    uncached = Usage(input_tokens=1_000_000)
    written = Usage(cache_creation_tokens=1_000_000)
    assert modelled_cost_usd(written) > modelled_cost_usd(uncached)
    hour = modelled_cost_usd(written, cache_write_multiplier=CACHE_WRITE_1H_MULTIPLIER)
    assert hour > modelled_cost_usd(written, cache_write_multiplier=CACHE_WRITE_5M_MULTIPLIER)


def test_the_constants_are_used_rather_than_duplicated_literals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Move a constant and the model must move with it.

    Duplicated literals would make the constants documentation instead of the
    pricing, and the next rate change would be applied in one place of two.
    """
    usage = Usage(input_tokens=1_000_000, cache_read_tokens=1_000_000, output_tokens=1_000_000)
    before = modelled_cost_usd(usage)

    monkeypatch.setattr(accounting, "INPUT_USD_PER_MTOK", INPUT_USD_PER_MTOK * 2)
    assert modelled_cost_usd(usage) != before
    monkeypatch.undo()

    monkeypatch.setattr(accounting, "OUTPUT_USD_PER_MTOK", OUTPUT_USD_PER_MTOK * 2)
    assert modelled_cost_usd(usage) != before
    monkeypatch.undo()

    # Reads are priced by their own published dimension, not input x multiplier,
    # so this is the constant to move. Setting it to the input rate must collapse the
    # cache-aware model onto the flat one.
    monkeypatch.setattr(accounting, "CACHE_READ_USD_PER_MTOK", INPUT_USD_PER_MTOK)
    assert modelled_cost_usd(usage) == _flat_cost(usage), "reads now priced as uncached input"
    monkeypatch.undo()

    # Writes default through the module attribute, not a value bound at definition
    # time, or monkeypatching here would be a silent no-op. It is the published
    # per-MTok dimension that governs, so that is what moves.
    monkeypatch.setattr(accounting, "CACHE_WRITE_5M_USD_PER_MTOK", 10.0)
    assert modelled_cost_usd(Usage(cache_creation_tokens=1_000_000)) == 10.0
    monkeypatch.undo()

    # The multiplier still governs the *explicit override* path, which is how a
    # 1-hour-TTL run is priced. Both routes have to stay live: the default reads a
    # published dimension, the override scales the input rate.
    assert modelled_cost_usd(
        Usage(cache_creation_tokens=1_000_000), cache_write_multiplier=CACHE_WRITE_1H_MULTIPLIER
    ) == round(INPUT_USD_PER_MTOK * CACHE_WRITE_1H_MULTIPLIER, 4)


# --- the per-model breakdown, and pricing each model at its own rates -------
#
# `parse_stream` keeps the model id, the provider and each model's own cost, so a trial that
# used a cheaper model is priced at that model's rates and the row records which price list
# applies to the dollars.


def test_the_per_model_breakdown_is_captured_and_survives_the_journal() -> None:
    """Provenance survives the journal round trip.

    A reader can tell *which model* and *whose price list*. `as_dict` -> `from_dict` is where
    that gets lost silently, because the flat counters round-trip regardless.
    """
    stream = [
        _line(
            type="result",
            total_cost_usd=1.0599,
            modelUsage={
                "us.anthropic.claude-opus-5": {
                    "inputTokens": 658,
                    "outputTokens": 12628,
                    "cacheReadInputTokens": 868251,
                    "cacheCreationInputTokens": 49085,
                    "costUSD": 1.0598967499999998,
                    "canonicalModel": "claude-opus-5",
                    "provider": "bedrock",
                },
            },
        ),
    ]
    m = parse_stream(stream)
    assert len(m.usage.models) == 1
    only = m.usage.models[0]
    assert only.model_id == "us.anthropic.claude-opus-5"
    assert only.provider == "bedrock", "the field that says which price list applies"
    assert only.canonical_model == "claude-opus-5"
    assert only.input_tokens == 658 and only.output_tokens == 12628
    assert only.reported_cost_usd == pytest.approx(1.0598967, abs=1e-6)

    # The flat counters must still agree with the breakdown, or two figures in one row
    # disagree and nothing says which is right.
    assert m.usage.input_tokens == sum(x.input_tokens for x in m.usage.models)
    assert m.usage.output_tokens == sum(x.output_tokens for x in m.usage.models)

    back = Metrics.from_dict(m.as_dict())
    assert [x.as_dict() for x in back.usage.models] == [x.as_dict() for x in m.usage.models]


def test_a_modelusage_entry_with_only_token_counts_still_parses() -> None:
    """The provider's payload is not this harness's schema.

    An entry with no `provider`, `canonicalModel` or `costUSD` is a real shape - other
    fixtures in this file record exactly that - and a `KeyError` here would abort a paid
    trial for a missing optional field.
    """
    stream = [
        _line(
            type="result",
            modelUsage={"m1": {"inputTokens": 100, "outputTokens": 20}},
        ),
    ]
    m = parse_stream(stream)
    assert m.usage.models[0].provider == ""
    assert m.usage.models[0].reported_cost_usd is None
    assert m.usage.input_tokens == 100


def test_a_non_dict_modelusage_entry_cannot_abort_a_paid_trial() -> None:
    """`parse_stream` runs outside the try that guards the subprocess.

    So an `AttributeError` raised while parsing kills the harness on a trial that has
    already been paid for, and takes the remaining trials of the run with it. The filter
    has to sit in front of the flat sums, not only in front of the per-model comprehension.
    """
    stream = [
        _line(
            type="result",
            modelUsage={"good": {"inputTokens": 5, "outputTokens": 1}, "bad": None},
        ),
    ]
    m = parse_stream(stream)
    assert m.usage.input_tokens == 5
    assert [x.model_id for x in m.usage.models] == ["good"]


def test_per_model_and_aggregate_pricing_agree_on_the_recorded_run() -> None:
    """The equality the report's arm-B figure depends on, measured not assumed.

    `modelled_cost_usd` prices every token at Opus 5 rates; `per_model_cost_usd` prices each
    model at its own. They agree here only because each recorded trial used exactly one
    model and it was Opus 5. The day this fails is the day a trial went mixed-model, and the
    aggregate figure stopped being the right one to quote.

    Pinned to GEN3 (`s3-local-validation-v1-fixed`): 5 streams and $5.89 are exact claims about
    that run. The streams are read through `recorded_runs.RunDir.streams`.
    """
    trials = _recorded("a")  # the grounded agent's id on disk in this archived run (arm B)
    assert len(trials) == 5
    for m in trials:
        assert len(m.usage.models) == 0, "recorded rows predate the breakdown; see below"

    # The rows on disk have no breakdown, so the equality is checked by re-parsing the raw
    # streams the rows were derived from - which is where the breakdown comes from.
    # `stream-a-*` deliberately: this run directory stores the grounded agent's files under `a`.
    streams = pinned_run(GEN3[0]).streams("stream-a-*.jsonl")
    assert (
        len(streams) == 5
    ), "the recorded arm-B streams (on-disk `stream-a-*`) are what this test measures"
    per_model_total = aggregate_total = 0.0
    for record in streams:
        parsed = parse_stream(record.lines)
        assert [x.provider for x in parsed.usage.models] == ["bedrock"], record.path.name
        assert per_model_cost_usd(parsed.usage) == modelled_cost_usd(parsed.usage), record.path.name
        per_model_total += per_model_cost_usd(parsed.usage)
        aggregate_total += modelled_cost_usd(parsed.usage)
    assert round(per_model_total, 2) == round(aggregate_total, 2) == 5.89


def test_an_unpriced_model_raises_rather_than_being_charged_as_opus() -> None:
    """Both plausible defaults are wrong in a way that hides.

    Falling back to Opus overstates a cheap model; skipping it understates the trial. Sonnet
    5 is why this is not theoretical: it is 0.733x its first-party list price in-region, not
    1.10x, so a "close enough" default is off by 50% in the direction of whichever arm ran it.
    """
    usage = Usage(
        input_tokens=1_000_000,
        models=[ModelUsage(model_id="anthropic.some-future-model-9", input_tokens=1_000_000)],
    )
    with pytest.raises(UnknownModelRate, match="some-future-model-9"):
        per_model_cost_usd(usage)

    # And an empty breakdown is a different error, because the caller wants the aggregate.
    with pytest.raises(ValueError, match="modelled_cost_usd"):
        per_model_cost_usd(Usage(input_tokens=10))


def test_rate_card_lookup_normalises_the_ids_bedrock_actually_sends() -> None:
    """A wrong card misprices silently; None raises. So None is the safe failure."""
    opus = BEDROCK_US_EAST_1_RATES["claude-opus-5"]
    assert rate_card_for("us.anthropic.claude-opus-5") == opus
    assert rate_card_for("claude-opus-5") == opus
    assert rate_card_for("CLAUDE-OPUS-5") == opus
    assert (
        rate_card_for("apac.anthropic.claude-haiku-4-5-20251001-v1:0")
        == BEDROCK_US_EAST_1_RATES["claude-haiku-4-5"]
    )
    # Unknown, and each of these must return None rather than the nearest-looking card.
    for unknown in ("", "claude-sonnet-4-5", "anthropic.claude-3-5-sonnet-20240620-v1:0"):
        assert rate_card_for(unknown) is None, unknown

    # A `global.` profile bills the cross-region column, ~9% under in-region. Stripping the
    # prefix and using the in-region card would overstate by 10% - the same mixed-price-list
    # error this module documents, embedded in the function meant to prevent it.
    global_card = rate_card_for("global.anthropic.claude-opus-5")
    in_region_card = rate_card_for("us.anthropic.claude-opus-5")
    assert global_card == BEDROCK_GLOBAL_RATES["claude-opus-5"]
    # Bound before the attribute read: `rate_card_for` returns `RateCard | None`, and a `None`
    # here would fail on the attribute rather than on the identity the test is about.
    assert global_card is not None and global_card.input_usd_per_mtok == 5.00
    assert in_region_card is not None and in_region_card.input_usd_per_mtok == 5.50


def test_sonnet_5_is_not_priced_by_scaling_the_first_party_list() -> None:
    """The measured counterexample to a rule that looked safe.

    Bedrock in-region is 1.10x first-party for Opus 5, Sonnet 4.6 and Haiku 4.5 - but Sonnet
    5 is 1.10x Anthropic's *introductory* $2/$10, i.e. 0.733x its $3/$15 list. Anything that
    derives a Bedrock rate by scaling a list price misprices it by 50%.
    """
    sonnet5 = BEDROCK_US_EAST_1_RATES["claude-sonnet-5"]
    assert sonnet5.input_usd_per_mtok == 2.20
    assert sonnet5.input_usd_per_mtok / 3.00 == pytest.approx(0.7333, abs=1e-4)
    assert sonnet5.input_usd_per_mtok / 2.00 == pytest.approx(1.10)
    # The cache *structure* does generalise - verified for all pinned models against the
    # published dimensions - so only the input/output anchors need pinning per model, **with
    # one exception**: a card carrying an explicit cache-read rate (Fable 5.1, 0.025x input)
    # is that exception stated as a pinned number, and the verifier checks it against its own
    # ratio. The write ratios hold for every card, override or not.
    for name, card in BEDROCK_US_EAST_1_RATES.items():
        if card.cache_read_usd_per_mtok_override is None:
            assert card.cache_read_usd_per_mtok == pytest.approx(
                card.input_usd_per_mtok * 0.1
            ), name
        else:
            assert card.cache_read_usd_per_mtok == card.cache_read_usd_per_mtok_override, name
            assert card.cache_read_usd_per_mtok < card.input_usd_per_mtok * 0.1, name
        assert card.cache_write_5m_usd_per_mtok == pytest.approx(
            card.input_usd_per_mtok * 1.25
        ), name


def test_a_zero_cache_count_is_distinguishable_from_a_blind_instrument() -> None:
    """Cache counters the graph does not carry are flagged unmeasured, never reported as zero.

    Strands' graph accumulates only inputTokens/outputTokens/totalTokens, so cache never
    reaches `GraphResult.accumulated_usage` - and Strands spells the write counter
    `cacheWriteInputTokens`, not the agent CLI's `cacheCreationInputTokens`. A zero read off
    the graph is a value the instrument could not have contradicted.
    """
    from types import SimpleNamespace

    blind = usage_from_graph_result(
        SimpleNamespace(accumulated_usage={"inputTokens": 100, "outputTokens": 10})
    )
    assert blind.cache_read_tokens == 0
    assert blind.cache_unmeasured is True, "no source could report cache: not a measured zero"

    # A node that reports usage *without* cache keys is a provider saying "no cache
    # activity" - Bedrock omits the keys rather than sending zeros - so that is a real zero.
    measured_zero = usage_from_graph_result(
        SimpleNamespace(
            accumulated_usage={"inputTokens": 100, "outputTokens": 10},
            results={"business": SimpleNamespace(accumulated_usage={"inputTokens": 100})},
        )
    )
    assert measured_zero.cache_unmeasured is False
    assert measured_zero.cache_read_tokens == 0

    # Strands' spelling is read where the graph drops it: off the per-node results.
    measured = usage_from_graph_result(
        SimpleNamespace(
            accumulated_usage={"inputTokens": 100, "outputTokens": 10},
            results={
                "business": SimpleNamespace(
                    accumulated_usage={"cacheReadInputTokens": 500, "cacheWriteInputTokens": 40}
                ),
                "architect_design": SimpleNamespace(
                    accumulated_usage={"cacheReadInputTokens": 200, "cacheWriteInputTokens": 20}
                ),
            },
        )
    )
    assert measured.cache_read_tokens == 700
    assert measured.cache_creation_tokens == 60
    assert measured.cache_unmeasured is False


def test_cache_tokens_are_counted_once_not_once_per_spelling_or_per_level() -> None:
    """Two double counts, both of which produced plausible-looking rows.

    `GraphState.accumulated_usage` *is* the sum of the per-node dicts, so reading both
    levels doubles every cache token the moment Strands starts forwarding them - a two-line
    upstream change. And a single dict carrying both spellings is one number twice.
    """
    from types import SimpleNamespace

    both_levels = usage_from_graph_result(
        SimpleNamespace(
            accumulated_usage={"inputTokens": 700, "cacheReadInputTokens": 700},
            results={
                "a": SimpleNamespace(accumulated_usage={"cacheReadInputTokens": 500}),
                "b": SimpleNamespace(accumulated_usage={"cacheReadInputTokens": 200}),
            },
        )
    )
    assert both_levels.cache_read_tokens == 700, "graph level wins; nodes are not added to it"

    both_spellings = usage_from_graph_result(
        SimpleNamespace(
            accumulated_usage={"inputTokens": 1},
            results={
                "a": SimpleNamespace(
                    accumulated_usage={
                        "cacheWriteInputTokens": 50,
                        "cacheCreationInputTokens": 50,
                    }
                )
            },
        )
    )
    assert both_spellings.cache_creation_tokens == 50, "one number under two names, not two"


def test_the_token_log_line_reports_both_price_lists_and_never_raises() -> None:
    """It runs after the journal write on a trial already paid for.

    So a formatting fault or an unpriceable model must degrade to a worse log line, never to
    an exception that aborts the loop and loses the *remaining* trials of a paid run. The
    inputs come off disk, where nothing coerces types.
    """
    usage = Usage(
        input_tokens=658,
        output_tokens=12628,
        cache_read_tokens=868251,
        cache_creation_tokens=49085,
        models=[
            ModelUsage(model_id="us.anthropic.claude-opus-5", provider="bedrock", input_tokens=658)
        ],
    )
    line = token_log_line("t", "a", 1, Metrics(usage=usage, cost_usd=1.0599))
    assert "917,994 in" in line and "12,628 out" in line
    assert "bedrock us.anthropic.claude-opus-5" in line
    assert "reported $1.0599" in line, "what the CLI claimed, on the first-party list"
    assert "(per-model)" in line, "and what it cost on the list it ran against"

    # Arm X: no breakdown, so the line must say so rather than imply a provider.
    x = token_log_line("t", "x", 1, Metrics(usage=Usage(input_tokens=1_000_000)))
    assert "model unmeasured" in x
    assert "aggregate at Opus 5 rates" in x, "the reader must not have to guess which"

    # The shapes that must not raise. Every one of these is reachable from a journal row.
    for broken in (
        Metrics(usage=Usage(input_tokens=None)),  # type: ignore[arg-type]
        Metrics(usage=Usage(input_tokens=1), cost_usd="1.23"),  # type: ignore[arg-type]
        Metrics(usage=Usage(models=[ModelUsage(model_id="nope-9", input_tokens=1)])),
        Metrics(usage=Usage(models=[ModelUsage(model_id="claude-opus-5", input_tokens=None)])),  # type: ignore[arg-type]
        Metrics(),
    ):
        assert token_log_line("t", "a", 1, broken), "must return a line, not raise"


def test_a_null_token_count_on_disk_cannot_poison_every_derived_figure() -> None:
    """`Metrics.from_dict` defaults an explicit `null` as it defaults a *missing* key.

    `u.get("input_tokens", 0)` returns None for an explicit null, and a None token count
    would propagate into `total_input_tokens`, every price, and `as_dict`. The flat counters -
    the ones every figure is computed from - are guarded as `ModelUsage.from_dict` is.
    """
    m = Metrics.from_dict({"usage": {"input_tokens": None, "output_tokens": None}})
    assert m.usage.input_tokens == 0
    assert m.usage.total_input_tokens == 0
    assert modelled_cost_usd(m.usage) == 0.0
    assert m.as_dict()["usage"]["billed_tokens"] == 0


# --- the crash path, where the money was spent ----------------------------------
#
# `usage_from_graph_result` reads usage once, off the `GraphResult`. A trial that
# raises produces no `GraphResult`. `autonomous_agent/activity.py` harvests each
# role's usage incrementally into the ledger, so a crashed trial has a floor that
# covers every completed model call. These tests pin what that floor is allowed to
# claim.


def test_harvested_role_figures_sum_into_the_flat_counters_and_keep_the_breakdown() -> None:
    """The headline case: two roles harvested, one `Usage` out.

    The per-role dicts are running totals per role, so the flat counters are their sum and
    the breakdown survives - `by_role` is what makes a mixed-tier config priceable, and a
    crashed trial has the same claim on that as a completed one.
    """
    usage = accounting.usage_from_role_harvest(
        {
            "business": {
                "inputTokens": 18,
                "outputTokens": 16000,
                "cacheReadInputTokens": 310111,
                "cacheWriteInputTokens": 73481,
            },
            "architect_design": {
                "inputTokens": 18,
                "outputTokens": 45781,
                "cacheReadInputTokens": 578627,
                "cacheWriteInputTokens": 130517,
            },
        }
    )
    assert usage.input_tokens == 36
    assert usage.output_tokens == 61781
    assert usage.cache_read_tokens == 888738
    assert usage.cache_creation_tokens == 203998
    assert usage.billed_tokens == 36 + 888738 + 203998 + 61781, "computed from the harvest"
    assert set(usage.by_role) == {"business", "architect_design"}
    assert usage.by_role["business"]["cache_creation_tokens"] == 73481, (
        "the harvest's spelling is canonicalised, because `attribute_to_configured_model` "
        "and every report reader key on this module's names"
    )
    assert usage.cache_unmeasured is False, "the harvest carried cache keys"
    # Priceable, which is the whole point of recovering the numbers at all.
    assert modelled_cost_usd(usage) > 0


def test_a_harvested_total_is_a_floor_but_no_longer_a_floor_of_zero() -> None:
    """`partial` still True, and the record says *which kind* of partial it is.

    A harvest from a crashed trial covers every completed model call and misses whatever
    was in flight, so it is genuinely a floor. A reader of `trials.jsonl` must be able to
    tell "we have nothing" from "we have everything up to the crash".
    """
    harvested = accounting.usage_from_role_harvest({"business": {"inputTokens": 1000}})
    assert harvested.partial is True, "a floor is a floor; the harvest misses the call in flight"
    assert harvested.billed_tokens == 1000

    nothing = accounting.usage_from_role_harvest({})
    assert nothing.partial is True
    assert nothing.billed_tokens == 0

    # Both are partial, so `partial` alone cannot separate them: the provenance field is
    # what does, and it is the field a reader of the journal reads.
    d_harvested, d_nothing = harvested.as_dict(), nothing.as_dict()
    assert d_harvested["partial"] is True and d_nothing["partial"] is True
    assert d_harvested["token_source"] == accounting.TOKEN_SOURCE_ROLE_HARVEST
    assert d_nothing["token_source"] == accounting.TOKEN_SOURCE_UNMEASURED
    assert d_harvested["token_source"] != d_nothing["token_source"]
    # And the operator-facing line says it too, on a trial nobody will re-read for hours.
    line = token_log_line("t", "b", 2, Metrics(usage=harvested))
    assert "PARTIAL" in line and accounting.TOKEN_SOURCE_ROLE_HARVEST in line


def test_nothing_harvested_is_a_zero_that_is_not_claimed_as_measured() -> None:
    """`{}` means "not harvested" and must stay distinguishable from "all zero".

    A value the instrument could not have produced any other way is an instrument defect,
    not an observation.
    """
    nothing = accounting.usage_from_role_harvest({})
    assert nothing.billed_tokens == 0
    assert nothing.token_source == accounting.TOKEN_SOURCE_UNMEASURED
    assert nothing.token_source != accounting.TOKEN_SOURCE_ROLE_HARVEST
    assert nothing.token_source != accounting.TOKEN_SOURCE_GRAPH, "never claimed as measured"
    assert nothing.cache_unmeasured is True
    assert nothing.by_role == {}

    # A role present with no counts at all is the same claim by a different route: the
    # harvest ran and captured no key, so there is no measured zero to report.
    empty_role = accounting.usage_from_role_harvest({"business": {}})
    assert empty_role.token_source == accounting.TOKEN_SOURCE_UNMEASURED

    # ...whereas a key present with value 0 *is* a measurement, and must not be flattened
    # into the case above.
    real_zero = accounting.usage_from_role_harvest({"business": {"inputTokens": 0}})
    assert real_zero.token_source == accounting.TOKEN_SOURCE_ROLE_HARVEST
    assert real_zero.billed_tokens == 0


def test_the_graph_result_stays_the_measured_source_and_the_record_says_which() -> None:
    """A fallback must never silently outrank a real measurement.

    The `GraphResult` is authoritative for a completed trial; the harvest is for the crash
    path. `cost_usd` is None for arm X rather than holding a modelled figure for the same
    reason, so the two sources are labelled rather than merged.
    """
    from types import SimpleNamespace

    measured = usage_from_graph_result(
        SimpleNamespace(accumulated_usage={"inputTokens": 100, "outputTokens": 10})
    )
    assert measured.token_source == accounting.TOKEN_SOURCE_GRAPH
    assert measured.partial is False

    harvested = accounting.usage_from_role_harvest({"business": {"inputTokens": 100}})
    assert harvested.token_source == accounting.TOKEN_SOURCE_ROLE_HARVEST
    # Three distinct values, and the default is a fourth: a row without this field
    # says "unrecorded" rather than impersonating either source.
    assert (
        len(
            {
                accounting.TOKEN_SOURCE_GRAPH,
                accounting.TOKEN_SOURCE_ROLE_HARVEST,
                accounting.TOKEN_SOURCE_UNMEASURED,
                accounting.TOKEN_SOURCE_UNRECORDED,
            }
        )
        == 4
    )
    assert Usage().token_source == accounting.TOKEN_SOURCE_UNRECORDED


def test_an_unfamiliar_harvested_token_key_is_carried_rather_than_dropped() -> None:
    """Whether the agent level reports cache, and under which spelling, is not settled here.

    So the constructor copies what arrives instead of filtering against a fixed list: a key
    this module has never heard of is recorded per role, and deliberately *not* folded into
    any flat counter, because a flat counter has a price attached to it and an unknown key
    has no rate.
    """
    usage = accounting.usage_from_role_harvest(
        {
            "developer": {
                "inputTokens": 10,
                "outputTokens": 2,
                "totalTokens": 12,
                "reasoningTokens": 7,
            }
        }
    )
    assert usage.by_role["developer"]["reasoningTokens"] == 7, "carried verbatim"
    assert usage.by_role["developer"]["totalTokens"] == 12
    assert usage.input_tokens == 10 and usage.output_tokens == 2
    assert usage.billed_tokens == 12, "an unknown key is not priced, so it is not summed in"
    # And it survives the journal, which is the only place anyone will look for it later.
    back = Metrics.from_dict(Metrics(usage=usage).as_dict())
    assert back.usage.by_role["developer"]["reasoningTokens"] == 7

    # Both cache spellings resolve to one counter, and one dict carrying both is one number
    # twice - the same trap `usage_from_graph_result` documents.
    both = accounting.usage_from_role_harvest(
        {"business": {"cacheWriteInputTokens": 50, "cacheCreationInputTokens": 50}}
    )
    assert both.cache_creation_tokens == 50, "one number under two names, not two"

    # A harvest that reports no cache key at all cannot say cache was zero.
    blind = accounting.usage_from_role_harvest({"business": {"inputTokens": 5}})
    assert blind.cache_unmeasured is True
    assert blind.cache_read_tokens == 0


@sweep("journals")
def test_legacy_journal_rows_load_unrecorded_and_recorded_ones_round_trip() -> None:
    """Proved against the files on disk, not against a fixture.

    `token_source` has a default so that a journal row without the field loads: `""` is the
    honest value for such a row - it is not a claim that the numbers came from the graph,
    because the row does not say so.

    The population is partitioned on the recorded payload itself: a row with no `token_source`
    key must load as unrecorded and must not gain one, and a row that has one must round-trip it
    verbatim.

    The read goes through `recorded_runs.sweep_journal_rows`, which returns every row of every
    journal on disk with `has_token_source` as the evidence this test branches on, and skips only
    on an empty corpus - never on what it finds. `measure("journal rows", …)` prints the split -
    rows, legacy_rows, provenance_rows - as a `note:` line and lists it in the terminal summary.
    The test asserts only that rows exist, and each shape's own property wherever that shape is
    found; a corpus with no legacy row reports that and passes, because the round-trip half
    still ran.
    """
    rows = 0
    legacy_rows = 0
    for row in sweep_journal_rows():
        payload = row.payload.get("metrics")
        if not isinstance(payload, dict):
            continue
        rows += 1
        m = Metrics.from_dict(payload)
        recorded = payload.get("usage") or {}
        where = f"{row.run_id} line {row.line}"
        if row.has_token_source:
            # Written by a build that records provenance: it must survive the round trip
            # exactly, because a source that changed in transit is worse than none.
            assert m.usage.token_source == recorded["token_source"], where
            assert m.as_dict()["usage"]["token_source"] == recorded["token_source"], where
        else:
            legacy_rows += 1
            assert m.usage.token_source == accounting.TOKEN_SOURCE_UNRECORDED, where
            # The counts a report has already quoted must not move, and the key must
            # not appear in a row that never had it.
            assert "token_source" not in m.as_dict()["usage"], where
        assert m.usage.billed_tokens == (recorded.get("billed_tokens") or 0), where
    # A measurement over the corpus, not a floor: the loop uses every row, and the split is
    # reported rather than required.
    assert rows, "no journal row on disk carried metrics; this test would pass vacuously"
    measure("journal rows", rows=rows, legacy_rows=legacy_rows, provenance_rows=rows - legacy_rows)
    if not legacy_rows:
        print(
            "note: no pre-provenance journal row on disk; the legacy half of this proof was unexercised"
        )


def test_gen4s_crashed_trial_stays_as_recorded() -> None:
    """The crashed arm-X trial of GEN4 (`gen4-local-validation-v1`) stays as recorded.

    It is journalled `partial` with a zero. This test names one run, and skips as a missing
    fixture when this checkout does not hold it.
    """
    crashed = [row for row in pinned_run(GEN4[0]).journal_rows() if row.status == "error"]
    assert crashed, f"{GEN4[0]} recorded no crashed trial"
    for row in crashed:
        u = Metrics.from_dict(row.payload["metrics"]).usage
        assert u.partial is True and u.billed_tokens == 0
        assert u.token_source == accounting.TOKEN_SOURCE_UNRECORDED


def test_the_modelled_cost_never_lands_in_the_provider_cost_field() -> None:
    """The billed column never holds a modelled number.

    `Metrics.cost_usd` holds billed dollars or nothing. `modelled_cost_usd` is a
    free function over `Usage` for exactly that reason: there is no code path by
    which calling it writes a modelled number into the billed column.
    """
    m = Metrics()
    m.usage = Usage(input_tokens=1_000_000)
    assert modelled_cost_usd(m.usage) > 0
    assert m.cost_usd is None
    assert m.as_dict()["cost_usd"] is None
    assert "modelled_cost_usd" not in m.as_dict()


def test_both_arms_share_one_in_band_error_predicate_by_import() -> None:
    """The two arms must not be able to disagree about what a failure is.

    Both sides share one predicate, and it reads the *value* of the `error` key rather than
    matching the key: a tool whose successful output carries an empty `error` field - a
    `sandbox_shell` result shaped `{"output": "created\\n", "error": ""}`, exit 0 - is not a failure.

    Asserted by object identity rather than by behaviour: two functions that merely *agree* can
    drift apart. `test_arm_b_does_not_count_an_empty_error_field_as_a_failure` below drives
    `parse_stream` over a payload carrying an empty `error` field.
    """
    from autonomous_agent.activity import has_in_band_error as product_predicate
    from autonomous_agent.harness import accounting

    assert accounting.has_in_band_error is product_predicate


def test_arm_b_does_not_count_an_empty_error_field_as_a_failure() -> None:
    """The shared predicate, exercised through `parse_stream` rather than through the predicate alone."""
    lines = [
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "mcp__lorekeeper__search_code"},
                        {"type": "tool_use", "id": "t2", "name": "mcp__lorekeeper__get_component"},
                    ]
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": '{"results": [], "error": ""}',
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "content": '{"error": "no component found"}',
                        },
                    ]
                },
            }
        ),
    ]
    m = parse_stream(lines)
    assert m.mcp_calls_executed == 1, "the empty error field is not a failure"
    assert m.mcp_calls_failed == 1, "and a real in-band error still is"


# --- Pricing a fan-out child's tokens ---
#
# `attribute_to_configured_model` resolves a recorded role name to the model it ran on, and drops an
# entry it cannot resolve - deliberately, because pricing tokens against a model nobody recorded would
# be a guess. A fan-out child records its usage under `config.role_label(role, slice)`, so on a
# mixed-tier config an exact-match lookup would drop **every one of the Developer's tokens** from the
# priced view, silently.


def _mixed_config() -> dict[str, str]:
    """Two models across the four roles: the shape that makes `by_role` load-bearing at all."""
    return {
        "business": "us.anthropic.claude-opus-5",
        "architect_design": "us.anthropic.claude-opus-5",
        "developer": "us.anthropic.claude-sonnet-5",
        "executer": "us.anthropic.claude-sonnet-5",
    }


def _counts(n: int) -> dict[str, int]:
    return {
        "input_tokens": n,
        "output_tokens": n // 10,
        "cache_read_tokens": n * 8,
        "cache_creation_tokens": n * 2,
    }


def test_a_mixed_config_prices_each_role_against_its_own_model() -> None:
    """One bucket at two rates can only be charged at one of them, so per-role capture is what
    makes a mixed-tier config priceable exactly."""
    usage = Usage(by_role={"business": _counts(1000), "developer": _counts(500)})
    usage.input_tokens, usage.output_tokens = 1500, 150
    accounting.attribute_to_configured_model(usage, _mixed_config())

    priced = {m.model_id: m.input_tokens for m in usage.models}
    assert priced == {
        "us.anthropic.claude-opus-5": 1000,
        "us.anthropic.claude-sonnet-5": 500,
    }


def test_a_fan_out_childs_tokens_are_priced_against_its_roles_model() -> None:
    """Five `developer[S1]`…`developer[S5]` entries, no `developer` key in the config, and
    every token still reaches the Sonnet rate card rather than falling off it."""
    by_role = {"business": _counts(1000)}
    by_role.update({f"developer[S{n}]": _counts(100) for n in range(1, 6)})
    usage = Usage(by_role=by_role)
    accounting.attribute_to_configured_model(usage, _mixed_config())

    priced = {m.model_id: m.input_tokens for m in usage.models}
    assert priced == {
        "us.anthropic.claude-opus-5": 1000,
        "us.anthropic.claude-sonnet-5": 500,
    }, "5 x 100 developer tokens, summed under the model its role was configured with"
    assert modelled_cost_usd(usage) >= 0


def test_the_labelled_entries_were_dropped_before_the_fold_existed() -> None:
    """The fold is load-bearing rather than cosmetic: resolved by exact match alone, all five
    children resolve to nothing and the priced view contains only the Business Agent."""
    from autonomous_agent.config import role_family

    config = _mixed_config()
    labels = [f"developer[S{n}]" for n in range(1, 6)]
    assert all(config.get(label) is None for label in labels), "the defect: no exact match"
    assert all(config.get(role_family(label)) is not None for label in labels), "the fix"


def test_an_exact_key_still_wins_over_the_family() -> None:
    """The family is the fallback, not the lookup: a deployment that configures a model per
    slice keeps that precision instead of having it folded away."""
    usage = Usage(by_role={"developer[S1]": _counts(100), "developer[S2]": _counts(100)})
    accounting.attribute_to_configured_model(
        usage,
        {
            "developer": "us.anthropic.claude-sonnet-5",
            "developer[S1]": "us.anthropic.claude-opus-5",
        },
    )

    priced = {m.model_id: m.input_tokens for m in usage.models}
    assert priced == {
        "us.anthropic.claude-opus-5": 100,
        "us.anthropic.claude-sonnet-5": 100,
    }


def test_a_role_the_config_does_not_know_at_all_is_still_dropped() -> None:
    """The fold widens what resolves; it must not make everything resolve. A role absent from the
    configuration under both its own name and its family is a token nobody can price, and `models`
    being short is how the caller comes to say so."""
    usage = Usage(by_role={"gremlin[S1]": _counts(100), "developer": _counts(100)})
    accounting.attribute_to_configured_model(usage, _mixed_config())

    priced = {m.model_id: m.input_tokens for m in usage.models}
    assert priced == {"us.anthropic.claude-sonnet-5": 100}
    assert usage.models_configured == sorted(
        set(_mixed_config().values())
    ), "and what the run was configured with is still recorded in full"


# --- Three figures that carry their qualifier ---------------------------------------------
#
# **A number that is not what its fields claim must say so.** The `result`-event `usage`
# block sets `partial`, the crash-path harvest stamps `TOKEN_SOURCE_ROLE_HARVEST`, an empty
# harvest stamps `TOKEN_SOURCE_UNMEASURED`, and `usage_from_graph_result` flags a truthy
# non-dict `accumulated_usage` as "the one shape where a zero could pass for a measurement".
# These tests pin the same treatment for three more shapes.


def test_a_stream_with_no_result_event_says_its_counts_are_not_the_total() -> None:
    """The salvaged-timeout shape labels itself.

    `run_agent_arm` catches `subprocess.TimeoutExpired`, salvages the partial stdout ("a timed-out
    trial has still been paid for") and parses it like any other stream. Such a stream has **no
    terminal `result` event at all**, so nothing replaces `parse_stream`'s per-message
    accumulation - which is journalled `partial` with its own `token_source`, distinguishable
    from a stream that ran to completion.
    """
    m = parse_stream(
        [
            _line(type="assistant", message={"content": [], "usage": {"input_tokens": 10}}),
            _line(
                type="assistant",
                message={
                    "content": [],
                    "usage": {"output_tokens": 5, "cache_read_input_tokens": 100},
                },
            ),
        ]
    )
    assert m.usage.billed_tokens == 115, "the accumulation is still reported - it is all there is"
    assert m.usage.partial is True, "but never as a total"
    assert m.usage.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION, "and it names the instrument"
    # The result event is the only source of these three, so a truncated stream has none of them
    # and must not invent any. `cost_usd` staying None is what keeps a timed-out arm-B trial out
    # of `--arm-x-budget-usd`-style sums that read a populated cost as a measurement.
    assert m.cost_usd is None
    assert m.usage.models == []


def test_the_truncated_figure_is_not_a_floor_and_is_not_described_as_one() -> None:
    """Measured, because the obvious wording for a partial figure is wrong here.

    "A floor" is what the other two partial sources are - `role_harvest` is every completed model
    call, `unmeasured` is nothing at all - and a reader told "floor" corrects the number *upwards*.
    The per-message accumulation goes the other way in aggregate, and this test is the measurement,
    taken by re-parsing a real recorded arm-A stream with its single `result` line dropped, which
    is exactly the truncation a timeout leaves behind.

    The uncached counters are ~20x and ~56x **under** the authoritative `modelUsage` total, while
    both cache counters are **over** it - every turn re-reads the whole cached prefix and reports
    it again, so summing across turns counts one prefix once per turn. Net, `billed_tokens` reads
    1.8x too high. A view whose error changes direction per field is worse to trust silently than
    one that is simply wrong, which is the same argument the `result`-event `usage` block carries.

    Pinned to GEN5 (`gen5-local-validation-v1`, `stream-a-1.jsonl`): every figure below is an
    exact claim about that one stream, read through `recorded_runs.RunDir.stream`,
    which skips when the run or the file is absent.
    """
    record = pinned_run(GEN5[0]).stream("stream-a-1.jsonl")
    assert record.has_result_event, "a completed stream: the one result event is what gets dropped"
    lines = list(record.lines)

    def _is_result(line: str) -> bool:
        try:
            return bool(json.loads(line).get("type") == "result")
        except json.JSONDecodeError:
            return False

    kept = [line for line in lines if not _is_result(line)]
    assert len(lines) - len(kept) == 1, "one result event, and dropping it is the whole truncation"

    whole, truncated = parse_stream(lines), parse_stream(kept)
    assert whole.usage.billed_tokens == 444_220, "the authoritative modelUsage total"
    assert truncated.usage.billed_tokens == 808_672, "what the accumulation would have published"
    # Under on what is not cached...
    assert (truncated.usage.input_tokens, whole.usage.input_tokens) == (54, 1_093)
    assert (truncated.usage.output_tokens, whole.usage.output_tokens) == (143, 7_990)
    # ...and over on what is, by more than the shortfall.
    assert truncated.usage.cache_read_tokens > whole.usage.cache_read_tokens
    assert truncated.usage.cache_creation_tokens > whole.usage.cache_creation_tokens
    assert round(truncated.usage.billed_tokens / whole.usage.billed_tokens, 2) == 1.82

    # So the operator-facing line must not call it a floor. The other sources still do.
    line = token_log_line("t", "b", 1, truncated)
    assert "totals are not an aggregate" in line
    assert "floor" not in line, "the word is a claim about direction, and it would be false here"
    assert f"source {TOKEN_SOURCE_STREAM_ACCUMULATION}" in line
    floor_line = token_log_line("t", "x", 1, Metrics(usage=Usage(input_tokens=1, partial=True)))
    assert "totals are a floor" in floor_line, "arm X's floors keep the wording they earned"


def test_an_unusable_modelusage_with_no_usage_block_cannot_pass_for_a_total() -> None:
    """A result event whose `modelUsage` filters to nothing is labelled partial.

    `modelUsage` is filtered to dict-valued entries because a single non-dict entry would raise
    `AttributeError` outside the try that guards the subprocess, on a trial already paid for.
    When the filter removes **everything**, `entries` is empty and there is no sibling `usage`
    block to read, so the streaming accumulation is what remains - and it must not read as a
    completed measurement beside the cost figure the same event reports.
    """
    m = parse_stream([_line(type="result", total_cost_usd=1.5, modelUsage={"x": "oops"})])
    assert m.usage.models == [], "nothing usable was in there"
    assert m.usage.partial is True, "so nothing may be published as a total"
    assert m.usage.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION
    assert m.cost_usd == 1.5, "the provider's own cost is unaffected - it came from another key"

    # A result event carrying *neither* key is the same shape with the guard never reached, and is
    # covered by the same check rather than by a second branch that would have to guess how the
    # CLI's payload can vary.
    bare = parse_stream([_line(type="result", num_turns=3)])
    assert (
        bare.usage.partial is True and bare.usage.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION
    )
    assert bare.turns == 3, "what the event did say is still read"


def test_a_usable_result_event_still_publishes_an_unqualified_total() -> None:
    """The label must *not* fire on a healthy stream, pinned in both directions.

    A flag that marks everything partial is as useless as one that marks nothing, and this one sits
    on the path every healthy arm-B trial takes. `modelUsage` present and usable means the counts
    are the authoritative aggregate, so `partial` stays False and `token_source` stays silent -
    absence being the honest record for a row whose provenance was never in question.
    """
    healthy = parse_stream(
        [
            _line(type="assistant", message={"content": [], "usage": {"input_tokens": 5}}),
            _line(
                type="result",
                total_cost_usd=0.5,
                modelUsage={"m1": {"inputTokens": 100, "outputTokens": 20}},
            ),
        ]
    )
    assert healthy.usage.partial is False
    assert healthy.usage.token_source == TOKEN_SOURCE_UNRECORDED
    assert healthy.usage.input_tokens == 100, "still assignment, not accumulation"

    # And the `usage`-block fallback keeps its own label: partial, and *not* stamped
    # with the accumulation source, because its counters did come from the result event. The two
    # arm-B non-totals stay distinguishable on disk, which is the point of the field.
    fallback = parse_stream([_line(type="result", usage={"input_tokens": 11, "output_tokens": 2})])
    assert fallback.usage.partial is True
    assert fallback.usage.token_source == TOKEN_SOURCE_UNRECORDED
    assert fallback.usage.input_tokens == 11


@sweep("streams")
def test_no_recorded_arm_b_stream_takes_the_new_partial_path() -> None:
    """Every recorded stream carries the label its shape must carry.

    A stream that ends in a usable `result` event takes the assignment path; a change to
    `parse_stream` that touched it would silently restate a figure derived from these files.

    `measure("streams", …)` prints streams/completed/killed as a `note:` line and lists them in
    the terminal summary; the test asserts the killed shape's label wherever a killed stream is
    found - counted, reported when absent, never required.
    """
    # `recorded_runs.sweep_streams` returns every `stream-*.jsonl` on disk whichever letter it was
    # written under - the labels are a property of every `claude` transcript, not of one arm -
    # each carrying the evidence that decides its shape, and skips only on an empty corpus.
    # Four shapes, told apart by the raw events and not by the parser:
    #
    # * **completed**: one usable `result` event - the assignment path (`partial` False, source
    #   unrecorded, models present).
    # * **killed**: a killed `claude` writes no `result` event (`has_result_event` False), so its
    #   stream takes the accumulation path by construction.
    # * **errored**: an API error before a single token was billed - one `result` event with
    #   `is_error: true`, `terminal_reason` `api_error`, an empty `modelUsage` and zero usage
    #   (`result_is_error`). Labelled partial, source unrecorded, no models; the counts are a
    #   true zero, not a floor of a spend that happened.
    # * **errored_billed**: the same API-error result after billed turns - its `modelUsage` is a
    #   non-empty mapping (`result_billed`). Labelled exactly as a completed transcript, with
    #   non-zero counts: the money was spent and is counted.
    #
    # Each shape is asserted when found and reported when absent, never required.
    completed, killed, errored, errored_billed = 0, 0, 0, 0
    for record in sweep_streams():
        name = f"{record.run_id}/{record.path.name}"
        parsed = parse_stream(record.lines)
        if record.has_result_event and record.result_is_error and record.result_billed:
            errored_billed += 1
            assert parsed.usage.partial is False, f"{name}: billed before the API error, so a total"
            assert parsed.usage.token_source == TOKEN_SOURCE_UNRECORDED, name
            assert parsed.usage.models, f"{name}: the modelUsage behind a billed API error"
            assert parsed.usage.input_tokens > 0 and parsed.usage.output_tokens > 0, name
        elif record.has_result_event and record.result_is_error:
            errored += 1
            assert parsed.usage.partial is True, f"{name}: an unbilled API-error result, so partial"
            assert parsed.usage.token_source == TOKEN_SOURCE_UNRECORDED, name
            assert not parsed.usage.models, f"{name}: no modelUsage behind an unbilled API error"
            assert (parsed.usage.input_tokens, parsed.usage.output_tokens) == (0, 0), name
        elif record.has_result_event:
            completed += 1
            assert parsed.usage.partial is False, name
            assert parsed.usage.token_source == TOKEN_SOURCE_UNRECORDED, name
            assert parsed.usage.models, f"{name}: a usable modelUsage is why it is unaffected"
        else:
            killed += 1
            assert parsed.usage.partial is True, f"{name}: no result event, so partial"
            assert parsed.usage.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION, name
    measure(
        "streams",
        streams=completed + killed + errored + errored_billed,
        completed=completed,
        killed=killed,
        errored=errored,
        errored_billed=errored_billed,
    )
    if not killed:
        print("note: no killed stream on disk; the accumulation-path label was unexercised here")
    if not errored:
        print("note: no unbilled API-error stream on disk; the errored label was unexercised here")
    if not errored_billed:
        print("note: no billed API-error stream on disk; the errored_billed label was unexercised")
    if not completed:
        print(
            "note: no completed stream on disk; the assignment path rode on billed API errors only"
        )
    # The floor names the parser path it proves, not a stream shape. A billed API-error result
    # takes the assignment path (`partial` False, source unrecorded, `models` present) exactly as
    # a completed transcript does, so either is the evidence this floor exists for; a killed or
    # an unbilled stream is asserted when found and proves nothing here.
    assert completed or errored_billed, (
        "no stream reached a billed `result` event - the assignment path (partial False, token "
        "source unrecorded, models present) this floor exists to prove exercised; none found means "
        "the sweep is wrong"
    )
    assert MEASUREMENTS["streams"]["completed"] == completed


# --- Accounting floor names the parser path ----------------------------------------------------


def _one_stream_corpus(tmp_path: Path, *events: Mapping[str, object]) -> Path:
    """A fake runs root holding one run directory whose only transcript is `stream-b-1.jsonl` -
    the shape `recorded_runs.sweep_streams` reads - written from `events`, one JSON line each."""
    run = tmp_path / "corpus" / "smoketest-task-v1-25092026T2041"
    run.mkdir(parents=True)
    (run / "stream-b-1.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    return run.parent


_INIT = {"type": "system", "subtype": "init", "session_id": "s-1", "tools": []}
_TURN = {
    "type": "assistant",
    "message": {
        "content": [{"type": "text", "text": "working"}],
        "usage": {
            "input_tokens": 398,
            "output_tokens": 100,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    },
}
#: A result event in outline: the CLI ended on Bedrock's 403 (frozen credentials expired) after
#: 372 billed turns, so `modelUsage` is a real, non-empty mapping - the billed API-error shape,
#: and the assignment path in `parse_stream`.
_BILLED_API_ERROR = {
    "type": "result",
    "subtype": "success",
    "is_error": True,
    "terminal_reason": "api_error",
    "api_error_status": 403,
    "num_turns": 372,
    "total_cost_usd": 17.0,
    "result": "AWS authentication failed · refresh your AWS credentials and retry",
    "usage": {
        "input_tokens": 398,
        "output_tokens": 222651,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    },
    "modelUsage": {
        "us.anthropic.claude-fable-5-1": {
            "inputTokens": 398,
            "outputTokens": 222651,
            "cacheReadInputTokens": 0,
            "cacheCreationInputTokens": 0,
            "costUSD": 17.0,
            "provider": "bedrock",
            "canonicalModel": "claude-fable-5-1",
        }
    },
}
#: The unbilled API-error shape: a 503 before the first token, `modelUsage` `{}`, a zero
#: `usage` - the parser's `usage` floor branch, `partial` True, nothing billed.
_UNBILLED_API_ERROR = {
    "type": "result",
    "subtype": "success",
    "is_error": True,
    "terminal_reason": "api_error",
    "api_error_status": 503,
    "num_turns": 0,
    "total_cost_usd": 0.0,
    "result": "API Error: 503",
    "usage": {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    },
    "modelUsage": {},
}


def _drive_streams_sweep(monkeypatch: pytest.MonkeyPatch, root: Path) -> dict[str, object]:
    """Run the real `@sweep("streams")` test over `root` instead of the recorded corpus and hand back
    the figures it measured. `measure` overwrites `MEASUREMENTS["streams"]` - the terminal summary
    reads the latest call - so the entry is put back exactly as it was, whether the drive passed or
    raised."""
    # Bound first: after the patch the module's `sweep_streams` *is* the lambda.
    read = sweep_streams
    monkeypatch.setattr(sys.modules[__name__], "sweep_streams", lambda: read(root=root))
    before = MEASUREMENTS.get("streams")
    try:
        test_no_recorded_arm_b_stream_takes_the_new_partial_path()
        return dict(MEASUREMENTS["streams"])
    finally:
        if before is None:
            MEASUREMENTS.pop("streams", None)
        else:
            MEASUREMENTS["streams"] = before


def test_the_streams_floor_holds_on_a_billed_api_error_only_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corpus in which every stream is a billed API error, with no completed transcript. The
    parser takes the assignment path for each of them, which is what the floor exists to prove."""
    root = _one_stream_corpus(tmp_path, _INIT, _TURN, _BILLED_API_ERROR)
    before = MEASUREMENTS.get("streams")

    figures = _drive_streams_sweep(monkeypatch, root)

    assert figures["errored_billed"] == 1 and figures["completed"] == 0
    # `run_dirs` in the entry is `measure`'s own count of the recorded root, not of `root`.
    assert figures["streams"] == 1
    assert MEASUREMENTS.get("streams") == before, "the recorded corpus's entry is put back"


def test_the_streams_floor_still_fails_on_an_unbilled_api_error_only_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The zero-spend shape proves nothing about the assignment path: a corpus of it alone is not a
    corpus the sweep can vouch for, and the floor says which path it wanted to see."""
    root = _one_stream_corpus(tmp_path, _INIT, _UNBILLED_API_ERROR)
    before = MEASUREMENTS.get("streams")

    with pytest.raises(AssertionError, match="assignment path"):
        _drive_streams_sweep(monkeypatch, root)

    assert MEASUREMENTS.get("streams") == before


def test_the_context_tier_alias_resolves_to_the_base_models_card() -> None:
    """`us.anthropic.claude-opus-5[1m]` resolves to the card `claude-opus-5` resolves to.

    That id is a **CLI-side alias for the 1M-context tier**, not a Bedrock model id - `resolve_model`
    refuses one before any money is spent - so it reaches this function only as an arm-B `modelUsage`
    key. `per_model_cost_usd` also falls back to `canonical_model`, but a stream may omit
    `canonicalModel` - a shape `ModelUsage.from_dict` exists to parse - and an unresolved id there
    is `UnknownModelRate`: a refusal to price a trial that did spend money.
    """
    opus = BEDROCK_US_EAST_1_RATES["claude-opus-5"]
    assert rate_card_for("us.anthropic.claude-opus-5[1m]") == opus
    assert rate_card_for("claude-opus-5[1m]") == opus
    assert rate_card_for("CLAUDE-OPUS-5[1M]") == opus, "ids arrive in either case"

    # **Table selection is untouched**: a `global.` profile bills the cross-region column whether or
    # not it carries a tier, and picking up the in-region card here would overstate it by 10%.
    tiered_global = rate_card_for("global.anthropic.claude-opus-5[1m]")
    assert tiered_global == BEDROCK_GLOBAL_RATES["claude-opus-5"]
    assert tiered_global is not None and tiered_global.input_usd_per_mtok == 5.00

    # And an unpinned tier is still None, deliberately. A context tier is exactly the kind of thing
    # a provider prices separately - it is what the `global.` prefix does one level up - so stripping
    # any bracketed suffix would price a tier nobody has checked at the base card, silently. `1m` is
    # pinned because it is measured to be free: Opus 5's 1M window is its native window on both
    # price lists, so the base card is that tier's card.
    assert BASE_RATE_CONTEXT_TIERS == frozenset({"1m"}), "widen this only with a rate to point at"
    for unpriced in ("claude-opus-5[2m]", "claude-opus-5[200k]", "claude-opus-5[]", "[1m]"):
        assert rate_card_for(unpriced) is None, unpriced

    # A malformed id must still be a None rather than a wrong card: only a *trailing* suffix is
    # normalised, so a tier followed by a version stamp - a combination neither namespace produces -
    # fails loudly instead of being pattern-matched into something plausible.
    assert rate_card_for("claude-opus-5[1m]-20251001-v1:0") is None
    assert (
        rate_card_for("apac.anthropic.claude-haiku-4-5-20251001-v1:0")
        == BEDROCK_US_EAST_1_RATES["claude-haiku-4-5"]
    ), "and the version stamp on its own still normalises as it did"


def test_the_tier_alias_is_priceable_end_to_end_without_a_canonical_model() -> None:
    """The tier alias priced through `per_model_cost_usd`.

    A `modelUsage` entry whose key is the tier alias and which carries no `canonicalModel` - legal
    per `ModelUsage.from_dict`, where every key is optional - must not raise `UnknownModelRate`
    on a trial that has been paid for. The tokens are priced at the base card, which is that
    tier's card.
    """
    usage = Usage(
        models=[
            ModelUsage(
                model_id="us.anthropic.claude-opus-5[1m]",
                provider="bedrock",
                input_tokens=1_000_000,
            )
        ]
    )
    assert usage.models[0].canonical_model == "", "the shape that removed the other mitigation"
    assert per_model_cost_usd(usage) == INPUT_USD_PER_MTOK
    # The log line prices it too - it degrades rather than aborting a paid loop.
    assert "bedrock unpriced" not in token_log_line("t", "a", 1, Metrics(usage=usage))


# --- An installed rate card, and the canonical name factored out ---------------------------------
#
# `autonomous_agent/harness/bedrock_pricing.py` fetches a model's card from the Price List API; the harness
# installs it here so `rate_card_for` - and through it `per_model_cost_usd` - prices at the fetched
# rates, with the static tables as the fallback and `rate_source_for` naming which one priced a row.


def test_rate_card_for_prefers_an_installed_card_and_names_its_source() -> None:
    from autonomous_agent.harness.accounting import (
        STATIC_TABLE_SOURCE,
        RateCard,
        clear_installed_rate_cards,
        install_rate_cards,
        rate_source_for,
    )

    fable = "us.anthropic.claude-fable-5-1"
    static = BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert rate_card_for(fable) is static
    assert (
        rate_source_for(fable) == STATIC_TABLE_SOURCE == "static table (price list of 2026-09-11)"
    )

    fetched = RateCard(
        12.0, 60.0, cache_read_usd_per_mtok_override=0.3, cache_write_5m_usd_per_mtok_override=15.0
    )
    try:
        install_rate_cards({fable: fetched}, source="price-list-api 2026-09-26")
        # Resolved by canonical name, whatever spelling the row carries.
        assert rate_card_for(fable) is fetched
        assert rate_card_for("claude-fable-5-1") is fetched
        assert rate_card_for("us.anthropic.claude-fable-5-1[1m]") is fetched
        assert rate_source_for(fable) == "price-list-api 2026-09-26"
        assert rate_source_for("claude-fable-5-1") == "price-list-api 2026-09-26"
        # The in-region card never prices a `global.` id; the static Global table still does.
        assert (
            rate_card_for("global.anthropic.claude-fable-5-1")
            is BEDROCK_GLOBAL_RATES["claude-fable-5-1"]
        )
        assert rate_source_for("global.anthropic.claude-fable-5-1") == STATIC_TABLE_SOURCE
        # Another model is untouched.
        assert (
            rate_card_for("us.anthropic.claude-opus-5") is BEDROCK_US_EAST_1_RATES["claude-opus-5"]
        )
        assert rate_source_for("us.anthropic.claude-opus-5") == STATIC_TABLE_SOURCE
        # The explicit override is honoured; without it the write still derives from input.
        assert fetched.cache_write_5m_usd_per_mtok == 15.0
        assert fetched.cache_read_usd_per_mtok == 0.3
        assert RateCard(12.0, 60.0).cache_write_5m_usd_per_mtok == 12.0 * CACHE_WRITE_5M_MULTIPLIER
        # And the pricer follows the installed card.
        usage = Usage(
            input_tokens=1_000_000,
            models=[
                ModelUsage(
                    model_id=fable,
                    canonical_model="claude-fable-5-1",
                    input_tokens=1_000_000,
                    cache_read_tokens=1_000_000,
                    cache_creation_tokens=1_000_000,
                    output_tokens=1_000_000,
                )
            ],
        )
        assert per_model_cost_usd(usage) == round(12.0 + 0.3 + 15.0 + 60.0, 4)
    finally:
        clear_installed_rate_cards()
    assert rate_card_for(fable) is static
    assert rate_source_for(fable) == STATIC_TABLE_SOURCE


def test_canonical_model_name_normalises_every_recorded_shape() -> None:
    from autonomous_agent.harness.accounting import canonical_model_name

    assert canonical_model_name("us.anthropic.claude-fable-5-1") == ("claude-fable-5-1", False)
    assert canonical_model_name("global.anthropic.claude-fable-5-1") == ("claude-fable-5-1", True)
    assert canonical_model_name("eu.anthropic.claude-sonnet-4-6") == ("claude-sonnet-4-6", False)
    assert canonical_model_name("apac.anthropic.claude-haiku-4-5") == ("claude-haiku-4-5", False)
    assert canonical_model_name("us-gov.anthropic.claude-opus-5") == ("claude-opus-5", False)
    assert canonical_model_name("us.anthropic.claude-opus-5[1m]") == ("claude-opus-5", False)
    assert canonical_model_name("anthropic.claude-haiku-4-5-20251001-v1:0") == (
        "claude-haiku-4-5",
        False,
    )
    assert canonical_model_name("  Claude-Opus-5 ") == ("claude-opus-5", False)
    # An unpinned tier and a bare `-v2` are left as they are, so they resolve to nothing.
    assert canonical_model_name("us.anthropic.claude-opus-5[2m]") == ("claude-opus-5[2m]", False)
    assert canonical_model_name("claude-opus-5-v2") == ("claude-opus-5-v2", False)
    # `rate_card_for` is this function followed by the table lookup, so the two agree everywhere.
    for spelled in ("us.anthropic.claude-fable-5-1", "global.anthropic.claude-fable-5-1"):
        name, is_global = canonical_model_name(spelled)
        table = BEDROCK_GLOBAL_RATES if is_global else BEDROCK_US_EAST_1_RATES
        assert rate_card_for(spelled) is table[name]


# --- usage_with_counters: the graph's shape with the harvest's numbers ------------------------------


def test_usage_with_counters_keeps_the_graph_shape_and_takes_the_harvest_numbers() -> None:
    """The four counters come from the harvest, the single attributed model carries the same four,
    `token_source` is the one named, and everything else is the graph's - without touching it."""
    fable = "us.anthropic.claude-fable-5-1"
    graph = Usage(
        input_tokens=10,
        output_tokens=20,
        cache_read_tokens=30,
        cache_creation_tokens=40,
        token_source=TOKEN_SOURCE_GRAPH,
        by_role={"developer": {"input_tokens": 10, "output_tokens": 20}},
        unaccounted_invocations=1,
    )
    attribute_to_configured_model(graph, {"developer": fable})
    harvest = {
        "input_tokens": 11,
        "output_tokens": 25,
        "cache_read_tokens": 33,
        "cache_creation_tokens": 44,
    }

    out = usage_with_counters(graph, harvest, token_source=TOKEN_SOURCE_ROLE_HARVEST)

    counters = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")
    assert tuple(getattr(out, c) for c in counters) == (11, 25, 33, 44)
    assert out.billed_tokens == 113
    assert [m.model_id for m in out.models] == [fable] and out.models[0].attributed
    assert tuple(getattr(out.models[0], c) for c in counters) == (11, 25, 33, 44)
    assert out.models[0].reported_cost_usd is None
    assert out.token_source == TOKEN_SOURCE_ROLE_HARVEST
    assert out.models_configured == [fable] and out.by_role == graph.by_role
    assert (out.partial, out.unaccounted_invocations) == (graph.partial, 1)
    # Pure: the graph's own figures are untouched, and the lists are copies.
    assert tuple(getattr(graph, c) for c in counters) == (10, 20, 30, 40)
    assert graph.models[0].output_tokens == 20 and graph.token_source == TOKEN_SOURCE_GRAPH
    assert out.models is not graph.models and out.by_role is not graph.by_role
    # Priced exactly as the graph is priced: one card, the harvest's numbers.
    assert per_model_cost_usd(out) > per_model_cost_usd(graph)

    # No model named: nothing to re-attribute, and the flat counters still move.
    flat = usage_with_counters(
        Usage(input_tokens=1), harvest, token_source=TOKEN_SOURCE_ROLE_HARVEST
    )
    assert flat.models == [] and flat.billed_tokens == 113
    # A missing counter reads zero rather than raising.
    assert (
        usage_with_counters(
            graph, {"output_tokens": 5}, token_source=TOKEN_SOURCE_ROLE_HARVEST
        ).billed_tokens
        == 5
    )

    # Two distinct models: the split cannot be re-attributed, so it is refused.
    mixed = Usage(models=[ModelUsage(model_id="a"), ModelUsage(model_id="b")])
    with pytest.raises(ValueError, match="more than one model"):
        usage_with_counters(mixed, harvest, token_source=TOKEN_SOURCE_ROLE_HARVEST)


# --- The three Developer keys ----------------------------------------------------------------------


def test_usage_by_role_names_the_three_developer_keys_and_splits_the_preflight_by_the_harvest() -> (
    None
):
    """The `integration` node is attributed to `developer[integration]`; its node figure carries the test
    preflight's spend too, so when the ledger harvest records `developer[test_preflight]`
    that figure is split back out under its own key - the three Developer assignments stay three keys and
    `role_family` folds them for pricing. A harvest without the preflight leaves the node figure whole; a
    recorded `executer` node still reads under its own name."""
    from types import SimpleNamespace

    from autonomous_agent.config import INTEGRATION_LABEL, role_family

    result = SimpleNamespace(
        results={
            "developer": SimpleNamespace(
                accumulated_usage={"inputTokens": 100, "outputTokens": 10}
            ),
            "integration": SimpleNamespace(
                accumulated_usage={
                    "inputTokens": 300,
                    "outputTokens": 30,
                    "cacheReadInputTokens": 60,
                    "cacheWriteInputTokens": 6,
                }
            ),
        }
    )
    harvest = {
        "developer[S-1]": {"inputTokens": 100, "outputTokens": 10},
        "developer[test_preflight]": {
            "inputTokens": 120,
            "outputTokens": 12,
            "cacheReadInputTokens": 20,
            "cacheWriteInputTokens": 2,
        },
        "developer[integration]": {"inputTokens": 180, "outputTokens": 18},
    }
    split = usage_by_role(result, harvest=harvest)
    assert set(split) == {"developer", INTEGRATION_LABEL, "developer[test_preflight]"}
    assert split[INTEGRATION_LABEL] == {
        "input_tokens": 180,
        "output_tokens": 18,
        "cache_read_tokens": 40,
        "cache_creation_tokens": 4,
    }
    assert split["developer[test_preflight]"] == {
        "input_tokens": 120,
        "output_tokens": 12,
        "cache_read_tokens": 20,
        "cache_creation_tokens": 2,
    }
    assert all(role_family(key) == "developer" for key in split)
    whole = usage_by_role(result)
    assert set(whole) == {"developer", INTEGRATION_LABEL}
    assert whole[INTEGRATION_LABEL]["input_tokens"] == 300
    # A preflight larger than the node figure (a figure the fold missed) never goes negative.
    big = usage_by_role(result, harvest={"developer[test_preflight]": {"inputTokens": 999}})
    assert (
        big[INTEGRATION_LABEL]["input_tokens"] == 0
        and big["developer[test_preflight]"]["input_tokens"] == 999
    )
    recorded = usage_by_role(
        SimpleNamespace(results={"executer": SimpleNamespace(accumulated_usage={"inputTokens": 5})})
    )
    assert set(recorded) == {"executer"}
