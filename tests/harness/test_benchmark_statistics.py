"""The statistical report content, as one block in the benchmark report.

`render_report` inserts `## Trials and statistics` immediately before `## Artifacts of this
execution` **only when an arm holds more than one trial**: the per-trial table, the overreach notes,
the sub-$1 low-cost rule, the per-arm aggregate (mean, median, CV), the two ratios (`B ÷ A`, `X ÷ B`,
never `X ÷ A`), the statuses and the *owed* section, as pure functions over
`Sequence[Trial]` + arms. A one-trial-per-arm render carries no block and keeps the pinned
headings, so a recorded run re-renders byte-identically.

Every test here is free: `render_report` is pure over what it is given plus a temporary run
directory. No corpus checkout, no container, no model.

The second half of this file tests the block's sections one by one: each test renders at two
trials per arm, so the block exists, and splits on the block's `### ` sub-headings.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path

from autonomous_agent.harness.abx_harness import (
    NO_LOREKEEPER_ARM,
    PIPELINE_ARM,
    PRICING_BASIS_GRAPH,
    PRICING_BASIS_HARVEST,
    SINGLE_AGENT_ARM,
    Gate,
    Trial,
    _trial_cost_usd,
    pricing_usage,
    record_bedrock_cost,
)
from autonomous_agent.harness.abx_sections import HEADING as ARTIFACTS_HEADING
from autonomous_agent.harness.accounting import STATIC_TABLE_SOURCE, Metrics, Usage
from autonomous_agent.harness.arm_run import (
    ARM_BLURBS,
    ARM_ORDER,
    BLANK,
    NOT_POOLED,
    VALID_PAIRS,
    _priced,
    _pricing_bases,
    _scoreable,
    render_report,
)
from autonomous_agent.harness.durations import wall_clock_text
from autonomous_agent.harness.scoring import OVERREACH_NOTES
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK
from tests.harness.test_abx_harness import _arm_x_row
from tests.harness.test_benchmark_trials import HEADINGS_AT_N_1

TASK = SAMPLE_TASK
CORPUS = SAMPLE_CORPUS
BLOCK_HEADING = "## Trials and statistics"
#: The block's sections, in order, as sub-headings of the one block.
PORTED_SECTIONS = (
    "### Per trial, as journalled",
    "### Overreach notes",
    "### Low-cost warnings",
    "### Aggregates, over each arm's completed code-writing trials costing $1.00 or more",
    "### The two ratios, and why there is no third",
    "### Statuses, and what the unscored trials cost",
    "### What this report does not establish, and what a human still owes it",
)


def _trial(
    arm: str,
    n: int = 1,
    *,
    status: str = "ok",
    input_tokens: int = 1_000_000,
    output_tokens: int = 20_000,
    wall_clock_s: float = 300.0,
    mcp_calls_executed: int = 7,
    tool_calls: int = 40,
    cost_usd: float | None = None,
    gate_ran: bool = True,
) -> Trial:
    """One journalled trial, built directly rather than run.

    `input_tokens` is what makes a trial priceable: a row with no billed tokens has no price rather
    than a zero one, so a test that wants a dollar figure has to give it some. `cost_usd` is the
    provider-billed figure the agent arms are judged on by the low-cost rule when the stream
    carried one. `gate_ran=False` is a trial the gate never reached (a `blocked` one).
    """
    t = Trial(task_id=TASK.id, arm=arm, trial=n, status=status)
    t.metrics = Metrics(
        wall_clock_s=wall_clock_s,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        tool_calls=tool_calls,
        mcp_calls_executed=mcp_calls_executed,
        cost_usd=cost_usd,
    )
    t.score.gate_ran = gate_ran
    return t


def _by_arm(trials: Sequence[Trial]) -> dict[str, list[Trial]]:
    grouped: dict[str, list[Trial]] = {}
    for t in trials:
        grouped.setdefault(t.arm, []).append(t)
    return grouped


def _render(tmp_path: Path, trials: Sequence[Trial], arms: tuple[str, ...] | None = None) -> str:
    """`render_report` over `trials` grouped per arm, the arms derived from the rows given."""
    grouped = _by_arm(trials)
    return render_report(
        task=TASK,
        corpus=CORPUS,
        trials=grouped,
        gate=Gate(enabled=False),
        model="us.anthropic.claude-fable-5-1",
        layout="mono",
        # `one`, the run id the heading pin is taken under: `## Run 1 - \`<run id>\``.
        run_id="one",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 5400, "b": 5400, "x": 9000},
        deviations=[],
        started_at=0.0,
        arms=arms or tuple(a for a in ARM_ORDER if a in grouped),
    )


def _block(body: str) -> str:
    """The text between the block's heading and the artifacts section that follows it."""
    assert BLOCK_HEADING in body, "no statistics block rendered"
    return body.split(BLOCK_HEADING, 1)[1].split(ARTIFACTS_HEADING, 1)[0]


def _section(block: str, heading: str) -> str:
    assert heading in block, f"{heading!r} missing from the block"
    rest = block.split(heading, 1)[1]
    return rest.split("\n### ", 1)[0]


def _table_rows(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith("|")]


def _row(text: str, prefix: str) -> str:
    rows = [ln for ln in _table_rows(text) if ln.startswith(prefix)]
    assert len(rows) == 1, f"expected one row starting {prefix!r}, found {rows}"
    return rows[0]


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def test_a_one_trial_render_has_no_statistics_block(tmp_path: Path) -> None:
    """One trial per arm: no `## Trials and statistics`, and the `## ` headings are exactly the
    ones of the one-trial `--arm b+x` pin (`HEADINGS_AT_N_1`), so a recorded
    run re-renders byte-identically. A three-arm one-trial render carries no block either."""
    body = _render(tmp_path, [_trial("b"), _trial("x")])
    assert BLOCK_HEADING not in body
    headings = [ln for ln in body.splitlines() if ln.startswith("## ")]
    assert headings == HEADINGS_AT_N_1
    for heading in PORTED_SECTIONS:
        assert heading not in body
    three = _render(tmp_path, [_trial(a) for a in ARM_ORDER])
    assert BLOCK_HEADING not in three


def test_two_trials_render_the_block_with_aggregate_and_ratios(tmp_path: Path) -> None:
    """Two `ok` scored trials for arms A and B each: the block sits immediately before
    `## Artifacts of this execution`, opens with the trial count per arm and the last-trial sentence,
    and holds every section - the per-trial table with one row per trial, the aggregate
    table with mean, median and CV, and the ratio section carrying `B ÷ A` and never `X ÷ A`."""
    body = _render(
        tmp_path,
        [
            _trial("a", 1, wall_clock_s=100.0),
            _trial("a", 2, wall_clock_s=140.0),
            _trial("b", 1, input_tokens=2_000_000, wall_clock_s=200.0),
            _trial("b", 2, input_tokens=2_000_000, wall_clock_s=280.0),
        ],
    )
    assert body.count(BLOCK_HEADING) == 1
    assert body.index(BLOCK_HEADING) < body.index(ARTIFACTS_HEADING)
    between = body[body.index(BLOCK_HEADING) : body.index(ARTIFACTS_HEADING)]
    assert "\n## " not in between, "the block is one section; nothing else sits between the two"
    headings = [ln for ln in body.splitlines() if ln.startswith("## ")]
    assert headings.index(BLOCK_HEADING) == headings.index(ARTIFACTS_HEADING) - 1

    block = _block(body)
    opening = block.strip().splitlines()[0]
    assert "arm A 2" in opening and "arm B 2" in opening, opening
    assert "last" in opening, "the sentence says the sections above show each arm's last trial"
    for heading in PORTED_SECTIONS:
        assert heading in block, heading
    assert [h for h in PORTED_SECTIONS if h in block] == list(PORTED_SECTIONS), "abx.py's order"
    assert block.index(PORTED_SECTIONS[0]) < block.index(PORTED_SECTIONS[-1])

    per_trial = _section(block, PORTED_SECTIONS[0])
    trial_rows = [ln for ln in _table_rows(per_trial) if ln.startswith("| `")]
    assert [ln.split("`")[1] for ln in trial_rows] == ["a1", "a2", "b1", "b2"]

    aggregate = _section(block, PORTED_SECTIONS[3])
    assert _cells(_row(aggregate, "| trials scored |")) == ["trials scored", "2", "2"]
    for label in ("Bedrock $, mean", "Bedrock $, median"):
        cells = _cells(_row(aggregate, f"| {label} |"))
        assert all(c.startswith("$") for c in cells[1:]), cells
    cv = _cells(_row(aggregate, "| Bedrock $, CV |"))
    assert all(c.endswith("%") for c in cv[1:]), "two priced rows per arm have a measured spread"
    wall = _cells(_row(aggregate, "| wall clock, mean |"))
    assert wall[1:] == [wall_clock_text(120.0), wall_clock_text(240.0)]

    ratios = _section(block, PORTED_SECTIONS[4])
    grounding = _row(ratios, "| arm B ÷ arm A |")
    assert "×" in grounding, grounding
    assert "means of 2 and 2 scored trials" in grounding
    orchestration = _row(ratios, "| arm X ÷ arm B |")
    assert "one of the two arms did not run" in orchestration and "×" not in orchestration
    for line in _table_rows(body):
        assert "arm X ÷ arm A" not in line, f"X ÷ A rendered as a table row: {line}"


def test_the_low_cost_rule_excludes_a_sub_dollar_trial_from_every_statistic(
    tmp_path: Path,
) -> None:
    """A $0.40 arm-B trial among three: marked in the per-trial table,
    absent from the aggregate - the mean is the two surviving rows' own price and wall clock, the
    scored count 2 with 1 excluded - and the low-cost section recites its figure, its basis and its
    recorded evidence."""
    cheap = _trial(
        "b",
        3,
        input_tokens=3_000_000,
        wall_clock_s=900.0,
        tool_calls=0,
        mcp_calls_executed=0,
        cost_usd=0.40,
    )
    body = _render(tmp_path, [_trial("b", 1), _trial("b", 2), cheap])
    block = _block(body)

    per_trial = _section(block, PORTED_SECTIONS[0])
    assert "WARN (< $1.00)" in _row(per_trial, "| `b3` |")
    for kept in ("b1", "b2"):
        assert "WARN" not in _row(per_trial, f"| `{kept}` |")
    big_price = _cells(_row(per_trial, "| `b1` |"))[3]
    assert big_price.startswith("$") and big_price == _cells(_row(per_trial, "| `b2` |"))[3]

    aggregate = _section(block, PORTED_SECTIONS[3])
    assert _cells(_row(aggregate, "| trials scored |")) == ["trials scored", "2"]
    assert _cells(_row(aggregate, "| excluded, cost < $1.00 |")) == ["excluded, cost < $1.00", "1"]
    assert _cells(_row(aggregate, "| Bedrock $, mean |")) == ["Bedrock $, mean", big_price]
    assert _cells(_row(aggregate, "| wall clock, mean |")) == [
        "wall clock, mean",
        wall_clock_text(300.0),
    ]
    assert "900" not in aggregate, "the excluded row's wall clock reaches no mean"

    warnings = _section(block, PORTED_SECTIONS[2])
    assert "- **WARN** `b3`: $0.4000 (provider, under $1.00)" in warnings
    assert "0 tool calls" in warnings and "0 Lorekeeper calls executed" in warnings
    assert "`b1`" not in warnings and "`b2`" not in warnings
    assert (
        "statistics for arm B use 2 of 3 completed code-writing trial(s); 1 excluded for cost "
        "under $1.00"
    ) in warnings


def test_a_ratio_is_withheld_when_either_arm_completed_nothing_to_average(
    tmp_path: Path,
) -> None:
    """At n=2 so the block renders: arm X journalled two
    `error` rows, so `X ÷ B` says an arm completed no scoreable trial and prints no multiple."""
    body = _render(
        tmp_path,
        [
            _trial("b", 1),
            _trial("b", 2),
            _trial("x", 1, status="error"),
            _trial("x", 2, status="error"),
        ],
    )
    ratios = _section(_block(body), PORTED_SECTIONS[4])
    row = _row(ratios, "| arm X ÷ arm B |")
    assert "an arm completed no scoreable trial" in row
    assert "×" not in row, "a multiple must not be printed over an arm with nothing scored"
    statuses = _section(_block(body), PORTED_SECTIONS[5])
    assert _cells(_row(statuses, "| arm X |"))[1:5] == ["2", "0", "0", "0"], "attempted 2, scored 0"
    assert _cells(_row(statuses, "| arm X |"))[5] == "2", "two error rows"


def test_every_markdown_table_in_the_block_keeps_one_width_per_row(tmp_path: Path) -> None:
    """A row whose pipe count differs from its header renders as broken markdown. Checked over every
    arm combination at two trials per arm, because the column count is a function of how many arms
    ran and that is exactly where a width bug would hide."""
    for r in range(1, len(ARM_ORDER) + 1):
        for combo in itertools.combinations(ARM_ORDER, r):
            body = _render(tmp_path, [_trial(a, n) for a in combo for n in (1, 2)])
            block = _block(body)
            assert "\n## " not in block
            width: int | None = None
            for line in block.splitlines():
                if not line.startswith("|"):
                    width = None
                    continue
                count = line.count("|")
                if width is None:
                    width = count
                assert count == width, (
                    f"--arm {'+'.join(combo)}: row has {count} pipes, table header has {width}: "
                    f"{line}"
                )


def test_the_block_is_pure_and_reproducible(tmp_path: Path) -> None:
    """Same rows in, same bytes out - which is what makes a re-render trustworthy."""
    trials = [_trial(a, n) for a in ARM_ORDER for n in (1, 2)]
    first, second = _render(tmp_path, trials), _render(tmp_path, trials)
    assert first == second
    assert _block(first) == _block(second)


# =====================================================================================================
# The block's sections, one by one. Each test renders two trials per arm, so
# `## Trials and statistics` exists, and splits on the block's `### ` sub-headings.
# =====================================================================================================

PER_TRIAL, OVERREACH, LOW_COST, AGGREGATE, RATIOS, STATUSES, OWED = PORTED_SECTIONS


def _two(arm: str, **kwargs: object) -> list[Trial]:
    """Two identical rows for `arm`, so a render over `arm` alone still carries the block."""
    return [_trial(arm, 1, **kwargs), _trial(arm, 2, **kwargs)]  # type: ignore[arg-type]


def _row_cells(block: str, row_prefix: str) -> dict[str, str]:
    """One per-trial table row as `{header: cell}`, so no assertion here counts pipes."""
    lines = block.splitlines()
    head = next(ln for ln in lines if ln.startswith("| trial | status |"))
    row = next(ln for ln in lines if ln.startswith(row_prefix))
    headers = [c.strip() for c in head.strip("|").split("|")]
    return dict(zip(headers, (c.strip() for c in row.strip("|").split("|"))))


def _rows_of(block: str, heading: str) -> list[str]:
    """The table rows (lines starting `|`) under one `### ` heading of the block."""
    return _table_rows(_section(block, heading))


def _scored_shape(
    t: Trial, *, touched: list[str], expected: list[str], verdicts: dict | None
) -> Trial:
    """Give a fixture trial the diff-derived fields the three recall columns read."""
    t.score.touched = touched
    t.score.expected = expected
    t.score.compiled = True
    if verdicts is not None:
        t.score.detail["gate"] = {"ran": True, "by_service": verdicts}
    return t


# --- the arms' order in the block ------------------------------------------------------------------


def test_arms_are_reported_in_the_order_the_journal_is_read_not_the_order_it_holds(
    tmp_path: Path,
) -> None:
    """The block sorts the journal's arms into `ARM_ORDER`, because `summarise` does not.

    `abx_harness.summarise` emits `b`, then `x`, then any other arm as an `extra` key - so arm A comes
    *last* there, contradicting the order it is spent in. The block's `shown` sorts
    the arms the mapping holds, whatever order it holds them in.
    """
    journal = [*_two(PIPELINE_ARM), *_two(NO_LOREKEEPER_ARM), *_two(SINGLE_AGENT_ARM)]
    block = _block(_render(tmp_path, journal))
    per_trial = [ln.split("`")[1] for ln in _rows_of(block, PER_TRIAL) if ln.startswith("| `")]
    assert per_trial == ["a1", "a2", "b1", "b2", "x1", "x2"]
    assert _cells(_rows_of(block, AGGREGATE)[0]) == ["", "arm A", "arm B", "arm X"]
    pair = _block(_render(tmp_path, [*_two(PIPELINE_ARM), *_two(NO_LOREKEEPER_ARM)]))
    assert _cells(_rows_of(pair, AGGREGATE)[0]) == ["", "arm A", "arm X"]
    # A journal re-rendered under a narrower recorded `arms` (a resume) still shows every arm with
    # rows, in the same order: the sections above the block already show them.
    narrower = _block(_render(tmp_path, journal, arms=(SINGLE_AGENT_ARM,)))
    assert _cells(_rows_of(narrower, AGGREGATE)[0]) == ["", "arm A", "arm B", "arm X"]


# --- unpriced rows and arm A's structural zero ------------------------------------------------------


def test_a_trial_that_recorded_no_tokens_has_no_price_rather_than_a_zero_one() -> None:
    """**A trial that never ran did not cost $0.0000; it has no cost.**

    `abx_harness._trial_cost_usd` prices whatever tokens a row recorded, and a row with none prices at
    an arithmetically correct `0.0`. Rendered, that would put `$0.0000` in the per-trial table of a report
    whose header promises an underivable cell reads `—` and never `0`. `_priced` is the guard, and it
    is deliberately not conditioned on status: a *completed* trial with no tokens has a blind
    instrument, not a free run.
    """
    assert (
        _priced(_trial(SINGLE_AGENT_ARM, status="blocked", input_tokens=0, output_tokens=0)) is None
    )
    assert _priced(_trial(SINGLE_AGENT_ARM, input_tokens=0, output_tokens=0)) is None
    priced = _priced(_trial(SINGLE_AGENT_ARM))
    assert priced is not None and priced > 0


def test_the_report_never_prints_a_zero_dollar_cell_for_a_trial_that_did_not_run(
    tmp_path: Path,
) -> None:
    """The end-to-end form of the test above, over the block itself."""
    trials = [
        _trial(a, n, status="blocked", input_tokens=0, output_tokens=0, wall_clock_s=0.0)
        for a in ARM_ORDER
        for n in (1, 2)
    ]
    block = _block(_render(tmp_path, trials))
    assert "$0.0000" not in block, "a trial that never ran must not be priced at zero"
    # ...and the em dash really is what took its place, in a row that exists.
    # `0 s`, not `0.0`: a wall clock is whole seconds (`durations.wall_clock_text`).
    assert f"| `a1` | blocked | 0 s | {BLANK} |" in block


def test_arm_a_s_lorekeeper_count_says_it_is_structural_everywhere_it_appears(
    tmp_path: Path,
) -> None:
    """Arm A is granted no MCP server, so its count has one possible value and is not a finding.

    A bare `0` beside a footnote calling it structural would make the reader do the join, so
    both tables say it in the cell.
    """
    trials = [
        _trial(a, n, mcp_calls_executed=0 if a == NO_LOREKEEPER_ARM else 7)
        for a in ARM_ORDER
        for n in (1, 2)
    ]
    block = _block(_render(tmp_path, trials))
    cells = _cells(_row(_section(block, AGGREGATE), "| Lorekeeper calls, total"))
    assert cells[1] == "0 (structural)", "arm A's cell must say why its zero is not an observation"
    assert cells[2] != "0 (structural)", "arm B's zero would be an observation, not a structure"
    # "Everywhere" includes the per-trial table.
    assert _row_cells(block, "| `a1` |")["LK calls"] == "0 (structural)"
    assert _row_cells(block, "| `b1` |")["LK calls"] != "0 (structural)"


# --- the discipline that makes the third arm honest ------------------------------------------------


def test_no_report_of_any_arm_combination_prints_an_x_over_a_ratio(tmp_path: Path) -> None:
    """**`X ÷ A` differs in two variables, so it attributes neither.**

    Arm A and arm X differ in both grounding and orchestration. This is the one arithmetic a
    three-arm report is most tempted into, and the reason the pair table is a constant rather than
    a nested loop over arms.
    """
    assert (PIPELINE_ARM, NO_LOREKEEPER_ARM) not in [(n, d) for n, d, _ in VALID_PAIRS]
    for r in range(1, len(ARM_ORDER) + 1):
        for combo in itertools.combinations(ARM_ORDER, r):
            body = _render(tmp_path, [t for a in combo for t in _two(a)], combo)
            # **Table rows only, deliberately.** The string `X ÷ A` *does* appear in the report -
            # in the sentence that says it is never printed, which is the point being made rather
            # than a violation of it. A bare substring test cannot tell a figure from a statement
            # about the absence of one.
            for line in _table_rows(body):
                assert (
                    "arm X ÷ arm A" not in line
                ), f"X ÷ A rendered as a table row for --arm {'+'.join(combo)}: {line}"


def test_the_grounding_ratio_is_withheld_when_arm_b_never_called_lorekeeper(
    tmp_path: Path,
) -> None:
    """Then the pair is two ungrounded runs and the quotient measures nothing about grounding:
    `B ÷ A` is printed with a disclaimer rather than as a finding.
    """
    pair = (NO_LOREKEEPER_ARM, SINGLE_AGENT_ARM)
    grounded = _block(_render(tmp_path, [t for a in pair for t in _two(a, mcp_calls_executed=7)]))
    ungrounded = _block(_render(tmp_path, [t for a in pair for t in _two(a, mcp_calls_executed=0)]))
    assert "not a grounding figure on this run" in ungrounded
    assert "not a grounding figure on this run" not in grounded
    # The withholding is of the *claim*, not of the row: the pair still appears, saying why.
    assert "arm B ÷ arm A" in ungrounded


def test_a_real_pair_does_produce_the_two_multiples(tmp_path: Path) -> None:
    """The complement of the withholding tests: when both arms have scored trials, ratios appear."""
    trials = [
        *_two(NO_LOREKEEPER_ARM, input_tokens=1_000_000),
        *_two(SINGLE_AGENT_ARM, input_tokens=2_000_000),
        *_two(PIPELINE_ARM, input_tokens=20_000_000),
    ]
    ratios = _section(_block(_render(tmp_path, trials)), RATIOS)
    grounding = _row(ratios, "| arm B ÷ arm A")
    orchestration = _row(ratios, "| arm X ÷ arm B")
    assert "×" in grounding and "×" in orchestration
    # Arm B has twice arm A's tokens and arm X ten times arm B's, so the multiples are ~2 and ~10.
    assert "1.98×" in grounding or "2.0" in grounding
    assert "9." in orchestration or "10." in orchestration


def test_the_report_says_which_figures_are_modelled_and_which_are_not_an_invoice(
    tmp_path: Path,
) -> None:
    block = _block(_render(tmp_path, [t for a in ARM_ORDER for t in _two(a)]))
    assert "Modelled, not billed" in block
    assert "not an invoice" in block
    assert (
        "first-party" in block
    ), "the reported column is on a different price list and must say so"


# --- the low-cost rule: a sub-$1 execution is warned, explained and excluded -----------------------
#
# The token profiles are load-bearing: the factory's defaults price at ~$6 on the Bedrock list, and
# 10k in / 500 out prices at ~$0.07. Each test guards its own premise through `_priced` rather than
# hardcoding either figure, so a price-list change moves the inputs, not the assertions.


def test_a_sub_dollar_trial_is_marked_and_its_evidence_is_recited(tmp_path: Path) -> None:
    small = _trial(
        SINGLE_AGENT_ARM,
        2,
        tool_calls=0,
        mcp_calls_executed=0,
        input_tokens=10_000,
        output_tokens=500,
    )
    block = _block(_render(tmp_path, [_trial(SINGLE_AGENT_ARM, 1), small]))
    assert "WARN" in block
    assert "`b2`" in _section(block, LOW_COST)
    assert "0 tool calls" in block, "the explanation recites recorded evidence"
    assert "(modelled" in block, "the warning names which cost figure judged it"


def test_agent_arms_are_judged_on_provider_cost_when_the_stream_priced_them(
    tmp_path: Path,
) -> None:
    cheap_bill = _trial(SINGLE_AGENT_ARM, 1)  # modelled ~$6...
    cheap_bill.metrics.cost_usd = 0.39  # ...but the provider billed under a dollar
    block = _block(_render(tmp_path, [cheap_bill, _trial(SINGLE_AGENT_ARM, 2)]))
    warnings = _section(block, LOW_COST)
    assert "**WARN** `b1`" in warnings
    assert "(provider" in warnings, "arms A/B are judged on the bill, not the model of it"


def test_arm_x_is_judged_on_its_modelled_cost_because_it_has_no_billed_one(
    tmp_path: Path,
) -> None:
    big_x = _trial(PIPELINE_ARM, 1)
    assert big_x.metrics.cost_usd is None
    block = _block(
        _render(tmp_path, [big_x, _trial(PIPELINE_ARM, 2, input_tokens=10_000, output_tokens=500)])
    )
    warnings = _section(block, LOW_COST)
    assert "`x2`" in warnings and "(modelled" in warnings
    assert "`x1`" not in warnings, "cost_usd=None must not read as $0 for arm X"


def test_the_dollar_is_a_threshold_not_a_neighbourhood(tmp_path: Path) -> None:
    at, under = _trial(SINGLE_AGENT_ARM, 1), _trial(SINGLE_AGENT_ARM, 2)
    at.metrics.cost_usd = 1.00
    under.metrics.cost_usd = 0.99
    warnings = _section(_block(_render(tmp_path, [at, under])), LOW_COST)
    assert "`b2`" in warnings
    assert "`b1`" not in warnings, "exactly $1.00 is not under $1.00"


def test_a_ratio_whose_arm_the_rule_emptied_is_withheld(tmp_path: Path) -> None:
    block = _block(
        _render(
            tmp_path,
            [
                *_two(NO_LOREKEEPER_ARM, input_tokens=10_000, output_tokens=500),
                *_two(SINGLE_AGENT_ARM),
            ],
        )
    )
    assert (
        "no trial in the statistics" in block
    ), "B ÷ A with every arm-A row excluded is not a figure"


def test_a_clean_run_still_states_the_rule_and_warns_nothing(tmp_path: Path) -> None:
    block = _block(_render(tmp_path, [t for a in ARM_ORDER for t in _two(a)]))
    assert LOW_COST in block
    assert "No trial priced under $1.00" in block
    assert "**WARN**" not in block, "no listed warning"
    assert "WARN (< $1.00)" not in block, "no marked per-trial row"


def test_an_unpriceable_trial_is_not_warned_on_cost(tmp_path: Path) -> None:
    """A row with no cost figure cannot be judged against a dollar - it is already reported as
    unpriceable by the pricing-coverage row, which is a different claim than 'cheap'."""
    ghost = _trial(SINGLE_AGENT_ARM, 2, input_tokens=0, output_tokens=0)
    assert _priced(ghost) is None and ghost.metrics.cost_usd is None
    block = _block(_render(tmp_path, [_trial(SINGLE_AGENT_ARM, 1), ghost]))
    assert "**WARN**" not in block and "WARN (< $1.00)" not in block
    assert "unpriceable" in block


def test_a_cheap_trial_with_nothing_wrong_on_record_says_so(tmp_path: Path) -> None:
    ordinary = _trial(SINGLE_AGENT_ARM, 1, input_tokens=10_000, output_tokens=500)
    block = _block(_render(tmp_path, [ordinary, _trial(SINGLE_AGENT_ARM, 2)]))
    assert (
        "flagged on cost alone" in block
    ), "the explanation must not invent a failure the journal does not record"


# --- the denied column ------------------------------------------------------------------------------
#
# `denied_tool_calls` is journalled per trial; the per-trial table shows it in a column so a >= $1
# trial with denials surfaces them (a sub-$1 row recites them in its warning). The column and the
# disclosure are annotation only - no mean, median, CV, ratio or scored count reads them.


def test_a_scored_trials_denials_are_a_column_and_a_disclosure_not_a_secret(
    tmp_path: Path,
) -> None:
    """A >= $1 grounded-arm trial with denials shows them in a column and a disclosure line."""
    denied = _trial(SINGLE_AGENT_ARM)
    denied.metrics.denied_tool_calls = 3
    price = _priced(denied)
    assert price is not None and price >= 1.0, "the gap is the scored row, not the warned one"
    block = _block(_render(tmp_path, [denied, _trial(SINGLE_AGENT_ARM, 2)]))
    cells = _row_cells(block, "| `b1` |")
    assert cells["denied"] == "3"
    headers = list(cells)
    assert headers.index("denied") == headers.index("tool calls") + 1, "beside `tool calls`"
    disclosure = next(
        ln for ln in block.splitlines() if "smaller sandbox than the surrounding prose" in ln
    )
    assert "`b1`" in disclosure, "the disclosure names the rows"
    assert (
        "Read `denied_tool_calls` before quoting any figure" in disclosure
    ), "the catalogue's sentence travels verbatim"
    assert disclosure in _section(block, PER_TRIAL), "under the table, where a reader quoting is"


def test_a_measured_zero_denial_renders_zero_and_discloses_nothing(tmp_path: Path) -> None:
    clean = _trial(SINGLE_AGENT_ARM)
    clean.metrics.denied_tool_calls = 0
    block = _block(_render(tmp_path, [clean, _trial(SINGLE_AGENT_ARM, 2)]))
    assert _row_cells(block, "| `b1` |")["denied"] == "0"
    assert "smaller sandbox" not in block, "a measured zero is not a denial"


def test_an_unrecorded_denial_count_renders_blank_not_zero(tmp_path: Path) -> None:
    """A journal that does not carry the key cannot say; `—` is the header's own rule.

    Defaulting the absent key to 0 would publish an unmeasured quantity as a measured zero - the
    exact claim the report's header promises never to make.
    """
    assert Metrics.from_dict({}).denied_tool_calls is None, "absent is not a measured zero"
    payload = _trial(SINGLE_AGENT_ARM).as_dict()
    del payload["metrics"]["denied_tool_calls"]
    block = _block(_render(tmp_path, [Trial.from_dict(payload), _trial(SINGLE_AGENT_ARM, 2)]))
    assert _row_cells(block, "| `b1` |")["denied"] == BLANK
    assert "smaller sandbox" not in block, "unrecorded is not a recorded denial"


def test_a_warned_rows_denials_stay_in_the_warning_not_the_scored_disclosure(
    tmp_path: Path,
) -> None:
    """The disclosure is about rows the statistics use; a sub-$1 row is not one of them and already
    recites its denials in *Low-cost warnings*."""
    small = _trial(SINGLE_AGENT_ARM, input_tokens=10_000, output_tokens=500)
    small.metrics.denied_tool_calls = 2
    block = _block(_render(tmp_path, [small, _trial(SINGLE_AGENT_ARM, 2)]))
    assert "2 denied tool call(s)" in block, "the low-cost explanation still recites them"
    assert "smaller sandbox" not in block, "no scored row has a denial"


# --- the vacuous gate -------------------------------------------------------------------------------
#
# The gate is differential and the corpus ships red, so a clean gate over an empty diff would read
# exactly like a real pass without a marker. Annotation only - no statistic reads a gate cell.


def test_a_clean_gate_over_an_empty_diff_says_it_is_vacuous(tmp_path: Path) -> None:
    """`Score.touched` empty + gate clean = nothing the gate tests changed, and the cell says so."""
    real = _trial(SINGLE_AGENT_ARM, 1)
    real.score.touched = ["ts-station-service"]
    vacuous = _trial(SINGLE_AGENT_ARM, 2)
    assert vacuous.score.touched == [] and vacuous.score.no_regressions
    block = _block(_render(tmp_path, [real, vacuous]))
    assert _row_cells(block, "| `b1` |")["gate"] == "clean"
    assert _row_cells(block, "| `b2` |")["gate"] == "clean (vacuous — no change)"
    assert "vacuous, so always read the gate beside `touched` and the diff" in _section(
        block, PER_TRIAL
    ), "the catalogue's reading rule travels with the marker"


def test_a_real_clean_gate_is_not_annotated_and_carries_no_footnote(tmp_path: Path) -> None:
    rows = _two(SINGLE_AGENT_ARM)
    for real in rows:
        real.score.touched = ["ts-station-service"]
    block = _block(_render(tmp_path, rows))
    assert _row_cells(block, "| `b1` |")["gate"] == "clean"
    assert "vacuous" not in block, "no marked cell, no footnote about one"


def test_a_gate_that_is_not_clean_is_never_marked_vacuous(tmp_path: Path) -> None:
    """`not clean` already claims nothing about the change, so the marker would be noise - and a
    blocked trial with an empty diff must stay `not clean`, not become `clean (vacuous)`."""
    blocked = _two(SINGLE_AGENT_ARM, status="blocked", gate_ran=False)
    assert all(t.score.touched == [] for t in blocked)
    block = _block(_render(tmp_path, blocked))
    assert _row_cells(block, "| `b1` |")["gate"] == "not clean"
    assert "vacuous" not in block


# --- the grounded arm's ambiguous zero --------------------------------------------------------------
#
# Arm B executing 0 Lorekeeper calls has two readings - the arm ignored the server, or the server
# never connected. `Metrics.mcp_tools_advertised` (parsed from each stream's init event) is the
# arbiter; rows without it stay honestly unresolved. Annotation: no statistic reads it.


def test_arm_b_s_ambiguous_zero_is_resolved_by_the_advertisement_when_recorded(
    tmp_path: Path,
) -> None:
    ignored = _two(SINGLE_AGENT_ARM, mcp_calls_executed=0)
    for t in ignored:
        t.metrics.mcp_tools_advertised = 10
    block = _block(_render(tmp_path, ignored))
    assert "the server connected and the arm ignored it" in block
    assert "advertised 10" in block

    dead = _two(SINGLE_AGENT_ARM, mcp_calls_executed=0)
    for t in dead:
        t.metrics.mcp_tools_advertised = 0
    assert "the server never connected" in _block(_render(tmp_path, dead))


def test_arm_b_s_ambiguous_zero_stays_ambiguous_on_an_old_journal(tmp_path: Path) -> None:
    """A row without the advertisement record must not read as either verdict."""
    old = _two(SINGLE_AGENT_ARM, mcp_calls_executed=0)
    assert all(t.metrics.mcp_tools_advertised is None for t in old)
    block = _block(_render(tmp_path, old))
    assert "predate the tool-advertisement record" in block
    assert "the server connected and the arm ignored it" not in block
    assert "the server never connected" not in block


def test_an_arm_b_that_called_lorekeeper_keeps_the_standing_ambiguity_sentence(
    tmp_path: Path,
) -> None:
    """No ambiguous zero on display, nothing to resolve - the general reading rule stays."""
    block = _block(_render(tmp_path, _two(SINGLE_AGENT_ARM)))
    assert "These tables cannot separate those two." in block
    assert "tool-advertisement record" not in block


# --- the invariant's known confound, explained and fenced -------------------------------------------


def test_a_false_invariant_with_recorded_pollution_carries_its_explanation(
    tmp_path: Path,
) -> None:
    """The journalled `unexpected_top_level_dirs` must reach the reader beside the False cell.

    A journal whose diff holds arm X's own `tasks.md` records `no_new_service` False (the diff is
    captured at run time), so the report gives such a row the catalogue's reading rule instead of
    an unexplained failure.
    """
    polluted = _trial(PIPELINE_ARM)
    polluted.score.invariants = {"no_new_service": False, "keys_agree": True}
    polluted.score.detail = {"unexpected_top_level_dirs": ["tasks.md"]}
    block = _block(_render(tmp_path, [polluted, _trial(PIPELINE_ARM, 2)]))
    assert _row_cells(block, "| `x1` |")["invariant"] == "False"
    footnote = next(ln for ln in block.splitlines() if "unexpected top-level" in ln)
    assert "`x1`" in footnote and "`tasks.md`" in footnote
    assert "check `unexpected_top_level_dirs` before reading" in footnote


def test_a_false_invariant_with_no_recorded_pollution_stays_unexplained(tmp_path: Path) -> None:
    """A real failure must not inherit the confound's excuse."""
    failed = _trial(PIPELINE_ARM)
    failed.score.invariants = {"keys_agree": False}
    block = _block(_render(tmp_path, [failed, _trial(PIPELINE_ARM, 2)]))
    assert _row_cells(block, "| `x1` |")["invariant"] == "False"
    assert "unexpected top-level" not in block


# --- the ratio footer, the caveats and the blurbs ---------------------------------------------------


def test_the_noise_sentence_states_this_runs_scored_counts_not_a_five_trial_designs(
    tmp_path: Path,
) -> None:
    """The ratio footer never says "At five trials..." regardless of the journal. The
    sentence recites the run's own scored counts: below two per arm it says there is no measured
    spread at all, and at two or more it keeps the CV screening rule."""
    one_scored = _block(
        _render(
            tmp_path,
            [
                _trial(NO_LOREKEEPER_ARM, 1),
                _trial(NO_LOREKEEPER_ARM, 2, status="error"),
                *_two(SINGLE_AGENT_ARM),
                *_two(PIPELINE_ARM),
            ],
        )
    )
    assert "At five trials" not in one_scored
    assert "no measured spread" in one_scored
    assert "arm A 1" in one_scored, "the recital carries the actual scored counts"
    five = _block(_render(tmp_path, [_trial(a, n) for a in ARM_ORDER for n in range(1, 6)]))
    assert "At five trials" not in five
    assert "not distinguishable from trial-to-trial noise" in five
    assert "arm A 5" in five


def test_the_caveats_no_longer_claim_arm_a_was_never_measured(tmp_path: Path) -> None:
    """The standing caveats carry no "never measured" claim about arm A: a caveat a run
    disproves is worse than a missing one. (Over the block: the report's own arm-A section keeps
    its own, separately pinned, wording.)"""
    block = _block(_render(tmp_path, [t for a in ARM_ORDER for t in _two(a)]))
    assert "never been measured" not in block
    assert "has ever been measured" not in block
    assert "none has ever been measured" not in block


def test_the_arm_a_caveats_travel_with_every_report(tmp_path: Path) -> None:
    """They are facts about the instrument, so a reader of the report must not have to find them in
    a module docstring: arm A's Lorekeeper count is structural, its noise floor exists only where
    this report's own `CV` rows supply one (the owed section, when arm A ran), and a cheaper arm A is
    not a case against Lorekeeper. (The report has its own arm-A section, pinned by
    `test_abx_benchmark.py`.)"""
    body = _render(tmp_path, [t for a in ARM_ORDER for t in _two(a)])
    block = _block(body)
    assert "structural zero" in block
    assert "a floor exists only where this report's own `CV` rows supply one" in _section(
        block, OWED
    )
    assert "not a case against Lorekeeper" in body
    without_a = _block(_render(tmp_path, [*_two(SINGLE_AGENT_ARM), *_two(PIPELINE_ARM)]))
    assert "a floor exists only where" not in without_a, "no arm A, no arm-A floor sentence"


def test_the_arm_blurbs_do_not_hardcode_a_lorekeeper_tool_count(tmp_path: Path) -> None:
    """The number of Lorekeeper read tools is a count that lives with the server, not this
    harness. The blurbs describe the surface without counting it; the journal records the
    advertised count per trial, which is where a number that can drift belongs."""
    for blurb in ARM_BLURBS.values():
        assert "**8**" not in blurb and "same 8 tools" not in blurb
    body = _render(tmp_path, [t for a in ARM_ORDER for t in _two(a)])
    assert "**8**" not in body
    assert "same 8 tools" not in body


def test_scoreable_is_trial_scored() -> None:
    """The block's row filter is `Trial.scored` - the one predicate `summarise` uses - so the two
    cannot drift."""
    ok, timed_out, plan_only = _trial("x", 1), _trial("x", 2, status="timeout"), _trial("x", 3)
    plan_only.metrics.implement_code = False
    assert [t.trial for t in _scoreable([ok, timed_out, plan_only, _trial("b", 4)], "x")] == [1]
    assert all(t.scored for t in _scoreable([ok, timed_out, plan_only], "x"))


# --- recall, correct recall and overreach in the block; unscored rows marked -------------------------


def test_the_per_trial_table_shows_recall_correct_recall_and_overreach_and_marks_unscored_rows(
    tmp_path: Path,
) -> None:
    """Three columns; a row that is not scored carries `(unscored: <status>)` on each of them."""
    expected = ["ts-common", "ts-user-service", "ts-order-service"]
    ok = _scored_shape(
        _trial("x", 1),
        touched=["ts-common", "ts-user-service", "ts-extra"],
        expected=expected,
        verdicts={
            "ts-common": {"built": "success", "compiled": True, "regressions": []},
            "ts-user-service": {"built": "success", "compiled": True, "regressions": ["T#t"]},
        },
    )
    killed = _scored_shape(
        _trial("a", 1, status="timeout"), touched=["ts-common"], expected=expected, verdicts=None
    )
    block = _block(_render(tmp_path, [ok, _trial("x", 2), killed]))
    rows = _rows_of(block, PER_TRIAL)
    header = rows[0]
    for column in ("recall", "correct recall", "overreach"):
        assert f"| {column} |" in header, header
    a1 = next(r for r in rows if r.startswith("| `a1` |"))
    x1 = next(r for r in rows if r.startswith("| `x1` |"))
    assert a1.count("(unscored: timeout)") == 3, a1
    assert "| 0.333 (unscored: timeout) |" in a1
    assert (
        "| — (unscored: timeout) |" in a1
    ), "no per-service verdict: correct recall is not recorded"
    assert "| 0 (unscored: timeout) |" in a1
    assert "(unscored" not in x1
    assert "| 0.667 | 0.333 | 1 |" in x1, x1


def test_overreach_notes_are_rendered_per_trial_and_the_empty_case_says_so(
    tmp_path: Path,
) -> None:
    ok = _scored_shape(
        _trial("x", 1), touched=["ts-common", "ts-extra"], expected=["ts-common"], verdicts={}
    )
    note = (
        "1 file changed (+2/−1) in `ts-extra`: ts-extra/N.java; gate: not built by the gate "
        "(outside the task's modules). Rationale (the arm's account, unverified): the e-mails "
        "render the points."
    )
    ok.score.detail[OVERREACH_NOTES] = {"ts-extra": note}
    block = _block(_render(tmp_path, [ok, _trial("x", 2), _trial("b", 1)]))
    section = _section(block, OVERREACH)
    assert f"- `x1` `ts-extra` — {note}" in section
    assert "the arm's own account" in section and "unverified" in section
    assert "`b1`" not in section, "a trial with no note is not listed"

    clean = _block(_render(tmp_path, [_trial("b", 1), *_two("x")]))
    assert "*No trial touched a service outside the reference set.*" in _section(clean, OVERREACH)


def test_aggregates_carry_recall_correct_recall_and_overreach_totals_over_scored_rows_only(
    tmp_path: Path,
) -> None:
    expected = ["ts-common", "ts-user-service"]
    x1 = _scored_shape(
        _trial("x", 1),
        touched=["ts-common", "ts-user-service", "ts-extra"],
        expected=expected,
        verdicts={
            "ts-common": {"built": "success", "compiled": True, "regressions": []},
            "ts-user-service": {"built": "failure", "compiled": False, "regressions": []},
        },
    )
    x2 = _scored_shape(
        _trial("x", 2), touched=["ts-common"], expected=expected, verdicts=None
    )  # a row without per-service verdicts
    killed = _scored_shape(
        _trial("x", 3, status="timeout"),
        touched=["ts-common", "ts-user-service"],
        expected=expected,
        verdicts={},
    )
    aggregate = _section(_block(_render(tmp_path, [x1, x2, killed])), AGGREGATE)
    assert (
        _cells(_row(aggregate, "| recall, mean |"))[1] == "0.750"
    ), "(1.0 + 0.5) / 2 over the two scored rows; the timeout is out"
    assert _cells(_row(aggregate, "| correct recall, mean |"))[1] == "0.500 (measured for 1 of 2)"
    assert _cells(_row(aggregate, "| overreach services, total |"))[1] == "1"
    assert (
        "counts a touched reference service only when the gate compiled it and found no regression "
        "in it" in aggregate
    )
    assert "not a claim that the feature works" in aggregate
    # No scored row at all: the cells are blank, never zero.
    empty = _section(_block(_render(tmp_path, [killed, _trial("x", 4, status="error")])), AGGREGATE)
    assert _cells(_row(empty, "| recall, mean |"))[1] == BLANK
    assert _cells(_row(empty, "| correct recall, mean |"))[1] == BLANK
    assert _cells(_row(empty, "| overreach services, total |"))[1] == BLANK


# --- the row's Bedrock figure and its source ---------------------------------------------------------


def test_the_report_prefers_the_row_figure_and_names_the_pricing_source(tmp_path: Path) -> None:
    """A row that carries `bedrock_cost_usd` renders it - the harness priced it at the rates it had
    installed when the money was spent - and the pricing note names the source(s) found in the rows;
    rows without the field fall back to the modelled figure and the static table is named."""
    priced = _trial(SINGLE_AGENT_ARM)
    priced.bedrock_cost_usd = 1.2345
    priced.pricing_source = "price-list-api 2026-09-26"
    assert _priced(priced) == 1.2345

    older = _trial(NO_LOREKEEPER_ARM)
    assert older.bedrock_cost_usd is None
    assert _priced(older) == _trial_cost_usd(older) is not None

    block = _block(
        _render(
            tmp_path,
            [priced, _trial(SINGLE_AGENT_ARM, 2), older, _trial(NO_LOREKEEPER_ARM, 2), *_two("x")],
        )
    )
    assert "Modelled, not billed" in block
    assert "price-list-api 2026-09-26" in block
    assert STATIC_TABLE_SOURCE in block, "the rows without a source are the static table's"
    assert "$1.2345" in block

    plain = _block(_render(tmp_path, [t for a in ARM_ORDER for t in _two(a)]))
    assert STATIC_TABLE_SOURCE in plain and "price-list-api" not in plain


# --- arm X priced over the ledger harvest ------------------------------------------------------------


def test_the_report_header_names_the_pricing_basis_beside_the_rate_source(tmp_path: Path) -> None:
    """A row priced over the ledger harvest: the cost cell is its `bedrock_cost_usd`, the token cells
    count the harvest, and the *Modelled, not billed* note names the basis beside the rate source.
    Rows that carry no basis render the note without the basis sentence."""
    harvested = _arm_x_row()
    record_bedrock_cost(harvested, model="us.anthropic.claude-fable-5-1")
    assert harvested.pricing_basis == PRICING_BASIS_HARVEST
    graphed = _arm_x_row(harvest=None, trial=2)
    record_bedrock_cost(graphed, model="us.anthropic.claude-fable-5-1")
    assert graphed.pricing_basis == PRICING_BASIS_GRAPH
    assert _pricing_bases([harvested, graphed, _trial(SINGLE_AGENT_ARM)]) == [
        PRICING_BASIS_HARVEST,
        PRICING_BASIS_GRAPH,
    ]
    assert _priced(harvested) == harvested.bedrock_cost_usd

    block = _block(_render(tmp_path, [harvested, graphed, _trial(SINGLE_AGENT_ARM)]))
    note = next(line for line in block.splitlines() if "Modelled, not billed" in line)
    assert (
        "Counted over: `role_harvest` (the ledger harvest); `graph_result` (the `GraphResult`)"
        in note
    )
    assert "researcher Agents" in note and "bedrock_cost_usd_graph" in note
    assert (
        f"{pricing_usage(harvested)[0].billed_tokens:,}" in block
    ), "the token cell counts the harvest"

    plain = _render(tmp_path, [t for a in ARM_ORDER for t in _two(a)])
    assert "Counted over:" not in plain


# --- the cache snapshot per arm ---------------------------------------------------------------------


def test_the_report_prints_the_snapshot_per_arm_and_never_pools_two_snapshots(
    tmp_path: Path,
) -> None:
    """Each arm's rows name the snapshot they were seeded from; a mean, median, CV or ratio over rows
    on different snapshots is refused - two snapshots are two generations, one more key of the
    generation rule the report already carries."""
    x1, x2, b1 = _trial("x", 1), _trial("x", 2), _trial("b", 1)
    x1.cache_baseline_digest = "a" * 64
    x2.cache_baseline_digest = "b" * 64
    b1.cache_baseline_digest = "a" * 64

    mixed = _block(_render(tmp_path, [x1, x2, b1]))
    assert "cache snapshot" in mixed
    assert "a" * 12 in mixed and "b" * 12 in mixed
    assert NOT_POOLED in mixed, "arm X's two rows are on two snapshots: no mean over them"
    assert "snapshots differ" in mixed

    x2.cache_baseline_digest = "a" * 64
    pooled = _block(_render(tmp_path, [x1, x2, b1]))
    assert NOT_POOLED not in pooled and "snapshots differ" not in pooled
    assert "a" * 12 in pooled

    # A pair whose two arms ran on different snapshots is not a ratio either.
    b1.cache_baseline_digest = "b" * 64
    unpaired = _block(_render(tmp_path, [x1, x2, b1]))
    assert NOT_POOLED not in unpaired, "each arm is on one snapshot; its own means still pool"
    assert "snapshots differ" in unpaired, "the X ÷ B pair is over two snapshots"

    # Rows without the field (no digest) render `unset` and pool with each other.
    plain = _block(_render(tmp_path, [_trial("x", 1), _trial("x", 2), _trial("b", 1)]))
    assert "cache snapshot" in plain and NOT_POOLED not in plain and "unset" in plain
