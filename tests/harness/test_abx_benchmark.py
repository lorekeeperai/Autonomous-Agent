"""`abx_benchmark.py`'s report: a zero that means "not measured" never prints in the shape of a
zero that means "none".

Three cells could describe a trial that crashed before any result as though it were a result:

- **`implementation`** reads `implement_code`, which is a *permission*, not an outcome: a trial that
  reached no Developer and wrote nothing does not say "code written".
- **the token table** carries the floor label `token_log_line` prints: a row of `0`s is not
  indistinguishable from a pipeline that spent nothing.
- **the cost table** prints no `0.00×` as the single-pair ratio: a formatted figure does not stand in
  for a cost nobody measured.

The report is the artifact a human reads, so a wrong cell in it is a wrong finding.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import json
import os
import shlex
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.containers import launch_env_of
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness import abx_flow, arm_credentials, harness_config
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_flow import FLOW_NAME, LEGACY_FLOW_NAME
from autonomous_agent.harness.abx_harness import (
    ARM_NAMING,
    JOURNAL_NAME,
    KNOWN_ARMS,
    Gate,
    LorekeeperHealth,
    Trial,
    declared_execution_budget_s,
    default_timeout_s,
)
from autonomous_agent.harness.abx_orchestrator import (
    RECORD_NAME,
    SCHEDULING_CONCURRENT,
    SCHEDULING_SEQUENTIAL,
    ArmOutcome,
    Journal,
    read_record,
    scheduling_deviation,
    scheduling_for,
)
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.arm_canary import CanaryVerdict
from autonomous_agent.harness.arm_container import container_env
from autonomous_agent.harness.arm_credentials import (
    ARM_ROLE_ARN_ENV,
    REFRESH_COMMAND,
    STORE_PROFILE_ENV,
    CredentialsUnavailable,
    HorizonVerdict,
)
from autonomous_agent.harness.arm_mcp import LOREKEEPER_SERVER_COMMAND
from autonomous_agent.harness.arm_run import (
    DEFAULT_TASK,
    EXIT_HARNESS_ERROR,
    EXIT_OK,
    EXIT_RERENDERED,
    EXIT_TRIAL_FAILED,
    LEGACY_REPORT_NAME,
    REPORT_NAME,
    RUN_ID_PREFIX,
    RUN_META_NAME,
    _deviations_for,
    _implementation_mode,
    _one_trial,
    _rerender,
    _write_run_meta,
    build_parser,
    complete_cell,
    completion_clause,
    credential_preflight,
    exit_code_for,
    exit_code_for_tasks,
    parse_arms,
    parse_tasks,
    per_task,
    render_report,
    report_paths_for,
    run_arms,
    trials_from_outcomes,
)
from autonomous_agent.harness.arm_store_probe import RETRY_DELAY_S
from autonomous_agent.harness.task import RETIRED_TASKS, TASKS, Task, get_task
from tests.harness import report_support
from tests.harness.launch_support import (
    SAMPLE_CORPUS,
    SAMPLE_TASK,
    register_sample_task,
    register_samples,
)
from tests.harness.preflight_fakes import (
    credential_preflight_with_fakes,
    store_answering,
    stub_pre_spend_probes,
)
from tests.harness.recorded_runs import FLOW_NAMES, REPORT_NAMES, RunDir
from tests.harness.report_support import _arm_x, _usable
from tests.harness.test_arm_credentials import (
    T1759_BUDGET_S,
    T1759_EXPIRY,
    T1759_NOW,
    T1759_RUN,
    T2041_EXPIRY,
    T2041_LAUNCH,
    FakeCredentials,
    FakeSession,
    FakeSessionFactory,
    Frozen,
)


def _report(tmp_path: Path, **trials: Trial) -> str:
    """`report_support._report` over the sample task on its corpus."""
    return report_support._report(
        tmp_path,
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        **trials,
    )


def _trial(status: str = "ok", arm: str = "x", **metrics: object) -> Trial:
    return Trial(
        task_id="t",
        arm=arm,
        trial=1,
        status=status,
        metrics=Metrics(**metrics),  # type: ignore[arg-type]
    )


def test_a_crashed_arm_x_is_not_reported_as_having_written_code() -> None:
    """Allowed to implement, never reached the Developer, wrote nothing."""
    cell = _implementation_mode(_trial("error", implement_code=True, developer_invocations=0))
    assert "code written**" not in cell
    assert "allowed to write code, but none was written" in cell
    assert "developer_invocations=0" in cell


def test_an_arm_x_that_ran_the_developer_is_reported_as_having_written_code() -> None:
    """The permission and the outcome agreeing is still the ordinary case, and still says so."""
    cell = _implementation_mode(_trial("ok", implement_code=True, developer_invocations=1))
    assert "**code written**" in cell
    assert "comparable" in cell


def test_a_plan_only_trial_is_still_called_out_as_not_comparable() -> None:
    """A plan-only arm X scores 0 on every diff-derived measure for a reason
    that is not orchestration, and the cell has to carry that consequence."""
    cell = _implementation_mode(_trial("ok", implement_code=False, developer_invocations=0))
    assert "**plan only**" in cell
    assert "NOT comparable" in cell


def test_a_journal_from_before_the_flag_says_so_rather_than_guessing() -> None:
    """`None` is a real third state - arm B has no such switch, and a journal row may lack the field."""
    assert "_not recorded_" in _implementation_mode(_trial("ok", implement_code=None))


def test_a_partial_trial_gets_a_floor_label_in_the_document_not_only_on_stdout(
    tmp_path: Path,
) -> None:
    """The token table must not present an unmeasured zero in the shape of a measured one."""
    body = _report(
        tmp_path,
        b=Trial(task_id="t", arm="b", trial=1, status="ok", metrics=Metrics(usage=Usage())),
        x=_trial("error", implement_code=True, usage=Usage(partial=True)),
    )

    assert "**PARTIAL**" in body
    assert "floor, not a total" in body


def test_no_ratio_is_printed_over_a_floor(tmp_path: Path) -> None:
    """`0.00×` for a cost nobody measured is worse than no row: a reader skimming a table reads the
    figure and not the footnote."""
    body = _report(
        tmp_path,
        b=Trial(
            task_id="t",
            arm="b",
            trial=1,
            status="ok",
            metrics=Metrics(usage=Usage(input_tokens=1000, output_tokens=1000)),
        ),
        x=_trial("error", implement_code=True, usage=Usage(partial=True)),
    )

    assert "0.00×" not in body
    assert "not computed" in body


def test_two_completed_trials_still_get_their_ratio(tmp_path: Path) -> None:
    """The suppression above must be a property of a *floor*, not of every report: a paired run where
    both arms completed is the case the whole harness exists for, and it still prints its ratio."""
    body = _report(
        tmp_path,
        b=Trial(
            task_id="t",
            arm="b",
            trial=1,
            status="ok",
            metrics=Metrics(usage=Usage(input_tokens=1000, output_tokens=1000)),
        ),
        x=_trial(
            "ok",
            implement_code=True,
            developer_invocations=1,
            usage=Usage(input_tokens=2000, output_tokens=2000),
        ),
    )

    assert "single-pair ratio (X ÷ B), Bedrock list" in body
    assert "**PARTIAL**" not in body


def test_a_trial_that_billed_nothing_gets_no_ratio_either(tmp_path: Path) -> None:
    """The other half of the same rule: a zero that never claimed to be a floor.

    `test_no_ratio_is_printed_over_a_floor` pins the case where the trial *says* it is a floor.
    But `usage_from_graph_result` over a `GraphResult` whose `accumulated_usage` is empty returns
    `billed_tokens=0, cache_unmeasured=True, **partial=False**` - a trial that never reported its
    usage without ever claiming to be partial. The ratio guard tests the numerator as well as the
    denominator, so arm X's zero does not print `0.00×`.

    A completed model call cannot cost zero tokens, so zero here is an absent measurement and must
    suppress the comparison.
    """
    body = _report(
        tmp_path,
        b=Trial(
            task_id="t",
            arm="b",
            trial=1,
            status="ok",
            metrics=Metrics(usage=Usage(input_tokens=1000, output_tokens=1000)),
        ),
        x=_trial(
            "ok",
            implement_code=True,
            developer_invocations=1,
            usage=Usage(cache_unmeasured=True),
        ),
    )

    assert "0.00×" not in body
    assert "not computed" in body
    # ...and it must not be described as a floor, because the trial never said it was one.
    assert "**PARTIAL**" not in body


def test_no_report_ever_prints_a_zero_ratio(tmp_path: Path) -> None:
    """The invariant behind both suppressions, stated once over every combination that can occur.

    `ratio`'s contract is that `0.00×` is never emitted, for either arm, whether the zero arrives as
    a floor, as an unreported usage total, or as a plain absence. Enumerated rather than argued.
    """
    zeros = (
        Usage(),
        Usage(partial=True),
        Usage(cache_unmeasured=True),
        Usage(input_tokens=0, output_tokens=0),
    )
    real = Usage(input_tokens=1000, output_tokens=1000)
    for usage in zeros:
        for b_usage, x_usage in ((real, usage), (usage, real), (usage, usage)):
            body = _report(
                tmp_path,
                b=Trial(task_id="t", arm="b", trial=1, status="ok", metrics=Metrics(usage=b_usage)),
                x=_trial("ok", implement_code=True, developer_invocations=1, usage=x_usage),
            )
            assert "0.00×" not in body, (b_usage, x_usage)


# --- arm A -------------------------------------------------------------------
#
# `parse_arms` accepts every spelling of an arm set, and `render_report` never prints a reproduce
# line spelling an arm set that function refuses.


def test_parse_arms_accepts_every_combination_in_any_order() -> None:
    """Seven non-empty subsets of three arms, and the returned tuple is always in spend order.

    Canonicalising means the caller cannot change what runs first by spelling the flag
    differently - `"x+b"` is `"b+x"` - which matters because the order is a cost
    decision: arm X is roughly ten times either agent arm.
    """
    assert parse_arms("a") == ("a",)
    assert parse_arms("B") == ("b",)
    assert parse_arms("X") == ("x",)
    assert parse_arms("a+B") == ("a", "b")
    assert parse_arms("a+X") == ("a", "x")
    assert parse_arms("B+X") == ("b", "x")
    assert parse_arms("a+B+X") == ("a", "b", "x")
    # order-insensitive, case-insensitive, whitespace-tolerant, and repeats collapse
    assert parse_arms("X+B+a") == ("a", "b", "x")
    assert parse_arms("x+b") == ("b", "x")
    assert parse_arms(" a + x ") == ("a", "x")
    assert parse_arms("B+B+X") == ("b", "x")


def test_parse_arms_keeps_the_legacy_both_meaning_two_arms() -> None:
    """`both` is a stored command's spelling and keeps its meaning.

    It appears in the reproduce line of stored reports, so it stays the grounded agent plus the
    pipeline, `("b", "x")` - expanding it to "every arm" would silently make a stored command
    spend a third arm's money.
    """
    assert parse_arms("both") == ("b", "x")
    assert parse_arms("BOTH") == ("b", "x")


def test_parse_arms_refuses_what_it_cannot_run() -> None:
    import argparse

    for bad in ("", "+", "c", "b+c", "bx", "a+b+x+c", "arma"):
        with pytest.raises(argparse.ArgumentTypeError, match="unknown arm"):
            parse_arms(bad)


def test_parse_arms_refuses_the_pre_rename_zero_with_its_own_message() -> None:
    """`0` is a former id of the control arm, so a reader pasting a stored report's reproduce
    line is told the ids moved rather than shown the generic refusal."""
    import argparse

    for spec in ("0", "0+A+B"):
        with pytest.raises(argparse.ArgumentTypeError) as excinfo:
            parse_arms(spec)
        assert str(excinfo.value).startswith(
            "'0' has not been an arm id since the 2026-08-28 renaming"
        ), spec


def test_a_reproduce_line_this_report_prints_is_one_parse_arms_accepts(tmp_path: Path) -> None:
    """The report tells a reader how to re-run it; that command has to be runnable.

    `render_report` joins the arms it ran with `+` and upper-cases them, so a three-arm run prints
    `--arm A+B+X`, and `parse_arms` must accept that spelling.
    """
    body = _report(
        tmp_path,
        a=_trial(arm="a"),
        b=_trial(arm="b"),
        x=_trial(arm="x"),
    )
    printed = [line for line in body.splitlines() if "--arm " in line]
    assert printed, "the report no longer prints a reproduce line"
    for line in printed:
        spelling = line.split("--arm ")[1].split()[0]
        assert parse_arms(spelling), spelling


def test_arm_a_absent_renders_no_arm_a_column_and_says_so(tmp_path: Path) -> None:
    """Additivity, from the report's side: a run without arm A gains no arm-A cell anywhere.

    The second half: the document has to *say* the control did not run, or a reader cannot tell a
    missing arm from a harness that never had one.
    """
    body = _report(tmp_path, b=_trial(arm="b"), x=_trial(arm="x"))
    assert "| arm A |" not in body
    assert "single pair (B ÷ A)" not in body
    assert "### Arm A" not in body
    assert "No Lorekeeper control ran" in body
    assert "`--arm A+B`" in body


def test_arm_a_present_gets_its_own_section_and_the_grounding_ratio(tmp_path: Path) -> None:
    """With arm A in the run, the report gains the control's section and the `B ÷ A` column.

    And it must **not** gain an `X ÷ A` anything: arm X differs from arm A in both grounding and
    orchestration, so one multiple over two changes attributes neither. That absence is as load-bearing
    as the presence of the other two.
    """
    body = _report(
        tmp_path,
        a=_trial(arm="a"),
        b=_trial(arm="b"),
        x=_trial(arm="x"),
    )
    assert "### Arm A — the no-Lorekeeper control" in body
    assert "single pair (B ÷ A)" in body
    assert "single pair (X ÷ B)" in body
    # The *column* must not exist; the prose explaining its absence must. "The report does not say
    # X" and "the report does not claim X" are different assertions, and only the second is made.
    assert "single pair (X ÷ A)" not in body
    assert "Δ X vs A" not in body
    assert "why no `X ÷ A` column" in body
    # The structural zero must never appear as a bare count.
    assert "**0 — Lorekeeper not granted" in body
    assert "none granted" not in body
    # And the missing noise floor has to be stated, not left as an empty cell.
    assert "No arm-A spread has ever been measured" in body


def test_every_markdown_table_keeps_one_width_per_arm_count(tmp_path: Path) -> None:
    """Column counts, over all seven arm combinations.

    Rendering is string concatenation, so a table whose header is built from the arms shown and whose
    rows are not produces a document that *looks* right in a diff and misaligns in every markdown
    viewer.
    """
    import itertools
    import re

    made = {"a": _trial(arm="a"), "b": _trial(arm="b"), "x": _trial(arm="x")}
    for size in (1, 2, 3):
        for combo in itertools.combinations(("a", "b", "x"), size):
            body = _report(tmp_path, **{k: made[k] for k in combo})
            header: int | None = None
            for i, line in enumerate(body.splitlines(), 1):
                if not line.startswith("|"):
                    header = None
                    continue
                pipes = line.count("|")
                if header is None:
                    header = pipes
                elif pipes != header and not re.fullmatch(r"\|[-|]+\|", line):
                    raise AssertionError(
                        f"arms={combo} line {i}: {pipes} columns under a {header}-column "
                        f"header: {line[:120]}"
                    )


# --- silent wrong outputs on arm combinations that include arm A ---------------


def test_the_grounding_ratio_does_not_depend_on_whether_arm_x_ran(tmp_path: Path) -> None:
    """`--arm A+B` must actually produce a `B ÷ A` number.

    The pair the `--arm` help itself calls "the pair that isolates Lorekeeper" is comparable
    without the pipeline: its cells hold the multiple rather than an em dash, and the cost row is
    computed.
    """
    body = _report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0))
    assert "single pair (B ÷ A)" in body
    assert "single pair (X ÷ B)" not in body, "a column for a pair that did not run"
    assert "**not computed**" not in body
    assert "B ÷ A), Bedrock list" in body
    # the multiple itself, not just its heading
    headline = next(ln for ln in body.splitlines() if ln.startswith("| cost, Bedrock"))
    assert "—" not in headline, headline


def test_a_failed_control_does_not_delete_the_orchestration_ratio(tmp_path: Path) -> None:
    """A control's failure must not destroy the comparison it sits beside.

    An arm-A trial that merely *failed* does not suppress `X ÷ B` - the headline multiple - across
    an arm-B/arm-X pair that both completed and were both measured.
    """
    broken = _usable("a", 1.0)
    broken.status = "error"
    body = _report(tmp_path, a=broken, b=_usable("b", 2.0), x=_usable("x", 8.0))
    headline = next(ln for ln in body.splitlines() if ln.startswith("| cost, Bedrock"))
    cells = [c.strip() for c in headline.strip().strip("|").split("|")]
    assert cells[-1] not in ("—", "**—**"), f"X ÷ B was suppressed by arm A's failure: {headline}"
    assert cells[-2] in ("—", "**—**"), f"B ÷ A should be suppressed, not X ÷ B: {headline}"


def test_a_one_arm_report_never_claims_a_comparison_it_does_not_have(tmp_path: Path) -> None:
    """`--arm A` renders a document that says "no comparison at all" and never "**two** single-pair
    comparisons".

    The count comes from the columns actually rendered rather than from "did the control arm run".
    """
    body = _report(tmp_path, a=_usable("a", 1.0))
    assert "contains no comparison at all" in body
    assert "carries **two** single-pair comparisons" not in body
    assert "carries no single-pair comparison at all" in body
    assert "With arm B beside it" not in body
    assert "licenses on its own: very little" in body


def test_no_paragraph_says_every_arm_holds_lorekeeper_when_one_does_not(tmp_path: Path) -> None:
    """The framing sentences follow arm A's presence.

    One opens the executive summary ("the same Lorekeeper grounding over MCP"); the other carries the
    infrastructure section's conclusion ("**Here both arms query the same knowledge base**, so it is a
    cost of the experiment and not of either arm") - which with arm A in the run would attribute the
    knowledge base's build cost to nobody, when there is an arm that never paid it.
    """
    with_control = _report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0), x=_usable("x", 8.0))
    assert "the same Lorekeeper" not in with_control
    assert "Here both arms query the same" not in with_control
    assert "arm A does not**" in with_control
    assert "the `B ÷ A` multiple below" in with_control
    # and the two-arm wording is untouched
    without = _report(tmp_path, b=_usable("b", 2.0), x=_usable("x", 8.0))
    assert "the same Lorekeeper" in without
    assert "Here both arms query the same" in without


def test_no_dollar_ceiling_is_claimed_for_the_agent_arms(tmp_path: Path) -> None:
    """The agent arms carry no `--max-budget-usd`, and the report's claim about the instrument's
    bounds says so.

    The sentence is dated in the report, so it stays true re-rendered over any run: a reader
    deciding whether a cheap agent trial was cheap or truncated needs to know which instrument
    ran it.
    """
    body = _report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0), x=_usable("x", 8.0))
    assert "Only arm B carries a dollar ceiling" not in body
    assert "The agent arms carry a dollar ceiling" not in body
    assert "Only arm X carries a dollar bound" in body
    assert "until 2026-08-27" in body
    # the two-arm report makes the same dated claim, whether or not arm A ran
    without = _report(tmp_path, b=_usable("b", 2.0), x=_usable("x", 8.0))
    assert "Only arm X carries a dollar bound" in without
    # every arm that ran gets its model and its cap named in the configuration table
    for label in ("arm A", "arm B", "arm X"):
        assert f"| model, {label} |" in body, label
    assert "| per-trial cap | arm A " in body


def test_the_arm_x_parity_variant_is_disclosed(tmp_path: Path) -> None:
    """The report describes the instrument, and arm X's instrument is a parity variant of the
    product - whole Lorekeeper server plus a scoped `git_fetch` tool on every role. The sentence
    is dated in the report, so it stays true re-rendered over any run."""
    body = _report(tmp_path, b=_usable("b", 2.0), x=_usable("x", 8.0))
    assert "parity variant" in body
    assert "git_fetch" in body
    assert "file_editor" in body, "the acceptEdits parity is part of the variant's disclosure"


def test_a_grounding_ratio_is_not_claimed_when_arm_b_made_no_lorekeeper_calls(
    tmp_path: Path,
) -> None:
    """`B ÷ A` is not labelled a grounding figure when arm B made no Lorekeeper call.

    An arm B whose Lorekeeper server connected can still make **0** MCP calls and work from local
    clones. Then neither arm of the pair used any grounding, and the figure compares an arm that
    had the tools and ignored them against one that never had them.

    The multiple is still printed — it is real arithmetic over two real observations — but it is
    not *labelled* as a grounding figure, and the caution says why. The zero deliberately covers two
    situations the journal cannot separate (ignored server, or server never connected), so the text
    names both and points at the transcript that can.
    """
    body = _report(
        tmp_path,
        a=_usable("a", 1.0),
        b=_usable("b", 2.0),  # `_usable` leaves mcp_calls_executed at 0
    )
    assert "not a grounding figure on this run" in body
    assert "**what the grounding cost**" not in body
    assert "`B ÷ A` is not a grounding figure on this execution" in body
    assert "ignored the server, or the server never connected" in body
    assert "licenses here: less than it was built to" in body
    # the multiple itself is still there: suppressing it would discard a real observation
    assert "single-pair ratio (B ÷ A), Bedrock list" in body


def test_the_grounding_claim_is_made_when_arm_b_did_use_lorekeeper(tmp_path: Path) -> None:
    """The other half, so the caveat cannot become unconditional.

    A caveat that fires whatever happened is worth nothing. With arm B recording Lorekeeper
    calls, `B ÷ A` is the grounding figure and the report says so.
    """
    grounded = _usable("b", 2.0)
    grounded.metrics.mcp_calls_executed = 7

    body = _report(tmp_path, a=_usable("a", 1.0), b=grounded)

    assert "**what the grounding cost**" in body
    assert "not a grounding figure" not in body
    assert "What this arm licenses.** With arm B beside it" in body


# --- correct recall, over-reach count, notes, and the partial marker ---------------------------


def _shaped(
    t: Trial, *, touched: list[str], expected: list[str], verdicts: dict | None = None
) -> Trial:
    t.score.touched = touched
    t.score.expected = expected
    t.score.gate_ran = True
    t.score.compiled = True
    if verdicts is not None:
        t.score.detail["gate"] = {"ran": True, "by_service": verdicts}
    return t


def _row(body: str, label: str) -> str:
    return next(ln for ln in body.splitlines() if ln.startswith(f"| {label} |"))


def test_the_metrics_table_carries_correct_recall_and_overreach_count_and_marks_unscored_cells(
    tmp_path: Path,
) -> None:
    expected = ["ts-common", "ts-user-service", "ts-order-service"]
    x = _shaped(
        _trial("ok", arm="x", implement_code=True, developer_invocations=1),
        touched=["ts-common", "ts-user-service", "ts-extra"],
        expected=expected,
        verdicts={
            "ts-common": {"built": "success", "compiled": True, "regressions": []},
            "ts-user-service": {"built": "success", "compiled": True, "regressions": ["T#t"]},
        },
    )
    b = _shaped(_trial("timeout", arm="b"), touched=["ts-common"], expected=expected)
    body = _report(tmp_path, b=b, x=x)
    recall = _row(body, "recall vs `expect_touched`")
    assert "| 0.333 (unscored: timeout) |" in recall and "| 0.667 |" in recall, recall
    correct = _row(body, "correct recall")
    assert "| not recorded (unscored: timeout) |" in correct, correct
    assert "| 0.333 |" in correct, correct
    count = _row(body, "over-reach count")
    assert "| 0 (unscored: timeout) |" in count and "| 1 |" in count, count
    names = _row(body, "over-reach")
    assert "| none (unscored: timeout) |" in names and "| `ts-extra` |" in names, names


def test_the_executive_summary_marks_a_timed_out_arms_touched_services_as_partial(
    tmp_path: Path,
) -> None:
    b = _shaped(
        _trial("timeout", arm="b"),
        touched=["ts-common", "ts-inside-payment-service"],
        expected=["ts-common"],
    )
    x = _shaped(
        _trial("ok", arm="x", implement_code=True, developer_invocations=1),
        touched=["ts-common"],
        expected=["ts-common"],
    )
    body = _report(tmp_path, b=b, x=x)
    row = _row(body, "services touched (from git, not self-report)")
    assert "`ts-common`, `ts-inside-payment-service` — partial, `timeout`" in row, row
    assert row.count("partial") == 1, "the completed arm's cell carries no marker"


def test_overreach_notes_paragraph_renders_when_any_arm_has_notes(tmp_path: Path) -> None:
    from autonomous_agent.harness.scoring import OVERREACH_NOTES

    note = "2 files changed (+9/\u22120) in `ts-extra`: a, b; gate: not built by the gate (outside the task's modules). No rationale is recorded in the trial's artifacts."
    x = _shaped(
        _trial("ok", arm="x", implement_code=True, developer_invocations=1),
        touched=["ts-common", "ts-extra"],
        expected=["ts-common"],
    )
    x.score.detail[OVERREACH_NOTES] = {"ts-extra": note}
    b = _shaped(_trial("ok", arm="b"), touched=["ts-common"], expected=["ts-common"])
    body = _report(tmp_path, b=b, x=x)
    assert "**Over-reach notes.**" in body
    assert f"arm X, `ts-extra` — {note}" in body
    assert "the arm's own account" in body
    without = _report(tmp_path, b=b)
    assert (
        "**Over-reach notes.**" not in without
    ), "no notes, no paragraph - never a block that reads empty"


def test_the_title_is_the_a_b_x_heading(tmp_path: Path) -> None:
    """The report's first line names the harness as A/B/X, never with an `AG` prefix."""
    body = _report(tmp_path, a=_trial("ok", "a"), b=_trial("ok", "b"), x=_trial("ok", "x"))
    first = body.splitlines()[0]
    assert first == (
        "# A/B/X benchmark: one execution of arm A (single agent, no Lorekeeper), "
        "arm B (single agent, with Lorekeeper) and arm X (the pipeline)"
    )
    assert "AG " + "A/B" not in body  # spelled apart: the naming scan must not see the literal


# --- the arms run through the orchestrator ------------------------------------------------------
#
# `main` is driven by no test in this repo (its preflights need a corpus, a scorer and a model), so
# the seams below are the pieces `main` is composed of: `build_parser`, `_deviations_for`,
# `run_arms` (the orchestrator call plus its record), `trials_from_outcomes` and `exit_code_for`.
# The "arms" are a fake `run_trial` monkeypatched on the module, exactly what `_one_trial` calls.

TASK = SAMPLE_TASK
CORPUS = SAMPLE_CORPUS
#: What a launch of this module names: the sample task on its corpus.
LAUNCH = ["--tasks", TASK.id, "--corpus", CORPUS.name]


@pytest.fixture(autouse=True)
def _sample_task_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


@pytest.fixture
def sample_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Task, Task]]:
    """The task registry holding the two sample tasks and nothing else, in registration order: the
    mono Maven task, then the many-repository Node task."""
    before = dict(TASKS)
    TASKS.clear()
    samples = register_samples(monkeypatch)
    yield samples
    TASKS.clear()
    TASKS.update(before)


THREE = ("a", "b", "x")


def _fake_run_trial(
    seen: dict[str, threading.Thread],
    *,
    barrier: threading.Barrier | None = None,
    fail: str = "",
) -> Callable[..., Trial]:
    """A `run_trial` that spends nothing: records its thread, optionally waits for the other arms
    (proving they ran at once, without sleeps), optionally raises as one arm's harness error."""

    def fake(task: Task, arm: str, trial: int, *args: object, **kwargs: object) -> Trial:
        seen[arm] = threading.current_thread()
        if arm == fail:
            raise RuntimeError("boom")
        if barrier is not None:
            barrier.wait()
        return Trial(task_id=task.id, arm=arm, trial=trial, status="ok")

    return fake


def _job(run_dir: Path, journal: Journal) -> Callable[[str], list[Trial]]:
    """The arm job `main` builds: one `_one_trial` per arm, journalled through the `Journal`."""

    def job(arm: str) -> list[Trial]:
        return [
            _one_trial(
                arm,
                TASK,
                CORPUS,
                run_dir / "corpus",
                run_dir,
                Gate(enabled=False),
                None,
                run_dir / "artifacts",
                estate=None,
                require_sandbox=False,
                timeout_s=1,
                append=journal.append,
            )
        ]

    return job


def test_sequential_flag_parses_and_default_is_concurrent_for_two_arms() -> None:
    parser = build_parser()
    default = parser.parse_args(["--arm", "b+x"])
    assert default.sequential is False
    assert scheduling_for(default.arm, sequential=default.sequential) == SCHEDULING_CONCURRENT
    forced = parser.parse_args(["--arm", "b+x", "--sequential"])
    assert forced.sequential is True
    assert scheduling_for(forced.arm, sequential=forced.sequential) == SCHEDULING_SEQUENTIAL
    one = parser.parse_args(["--arm", "x"])
    assert scheduling_for(one.arm, sequential=one.sequential) == SCHEDULING_SEQUENTIAL
    # The help states the default and why an operator would pass the flag.
    help_text = " ".join(parser.format_help().split())
    assert "--sequential" in help_text
    assert "concurrent" in help_text and "cheapest-first" in help_text


def test_arms_run_through_the_orchestrator_and_journal_once_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, threading.Thread] = {}
    barrier = threading.Barrier(3, timeout=10)
    monkeypatch.setattr(abx_benchmark, "run_trial", _fake_run_trial(seen, barrier=barrier))
    journal = Journal(tmp_path, TASK)

    outcomes = run_arms(
        THREE, _job(tmp_path, journal), scheduling=SCHEDULING_CONCURRENT, run_dir=tmp_path
    )

    assert list(outcomes) == list(THREE), "outcomes keep spend order"
    assert all(len(o.trials) == 1 and o.error == "" for o in outcomes.values())
    rows = [
        json.loads(ln) for ln in (tmp_path / JOURNAL_NAME).read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3 and {r["arm"] for r in rows} == set(THREE)
    assert len(journal.snapshot()) == 3
    results = json.loads((tmp_path / "trials.json").read_text(encoding="utf-8"))
    assert len(results["trials"]) == 3, "the journal rewrote results.json on every append"
    record = read_record(tmp_path)
    assert record is not None and record["scheduling"] == SCHEDULING_CONCURRENT
    assert set(record["arms"]) == set(THREE)
    assert all(v["trials"] == 1 and v["error"] == "" for v in record["arms"].values())
    # The last arm in spend order - arm X - ran on the calling thread; the others did not.
    assert seen["x"] is threading.current_thread()
    assert seen["a"] is not threading.current_thread()
    assert seen["b"] is not threading.current_thread()
    trials = trials_from_outcomes(outcomes)
    assert set(trials) == set(KNOWN_ARMS), "pre-seeded over every known arm"
    assert all(len(trials[arm]) == 1 for arm in THREE), "one row per arm (lists since AA-370)"
    assert exit_code_for(THREE, trials, outcomes) == EXIT_OK


def test_a_harness_error_in_one_arm_leaves_the_others_and_exits_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, threading.Thread] = {}
    monkeypatch.setattr(abx_benchmark, "run_trial", _fake_run_trial(seen, fail="b"))
    journal = Journal(tmp_path, TASK)

    outcomes = run_arms(
        THREE, _job(tmp_path, journal), scheduling=SCHEDULING_CONCURRENT, run_dir=tmp_path
    )

    assert outcomes["b"].error == "RuntimeError: boom" and outcomes["b"].trials == []
    assert outcomes["a"].trials and outcomes["x"].trials, "the other arms finished"
    assert "arm b" in capsys.readouterr().err
    record = read_record(tmp_path)
    assert record is not None and record["arms"]["b"]["error"] == "RuntimeError: boom"
    trials = trials_from_outcomes(outcomes)
    assert trials["b"] == [] and trials["a"] and trials["x"], "an arm that raised has no row"
    assert exit_code_for(THREE, trials, outcomes) == EXIT_HARNESS_ERROR
    # The mapping's other branches: a trial that did not
    # complete is 1, an asked-for arm that produced no Trial is 1, and a harness error wins.
    clean = {
        arm: ArmOutcome(arm=arm, started_at=0.0, finished_at=1.0, trials=[o.trials[0]])
        for arm, o in outcomes.items()
        if o.trials
    }
    ok = trials_from_outcomes(clean)
    assert exit_code_for(("a", "x"), ok, clean) == EXIT_OK
    assert exit_code_for(THREE, ok, clean) == EXIT_TRIAL_FAILED, "arm b asked for, no Trial"
    failed = dict(ok)
    failed["x"] = [Trial(task_id=TASK.id, arm="x", trial=1, status="timeout")]
    assert exit_code_for(("a", "x"), failed, clean) == EXIT_TRIAL_FAILED
    assert exit_code_for(THREE, failed, outcomes) == EXIT_HARNESS_ERROR


def test_the_report_renders_the_scheduling_row(tmp_path: Path) -> None:
    three = {"a": _trial(arm="a"), "b": _trial(arm="b"), "x": _trial(arm="x")}

    def reproduce_lines(body: str) -> list[str]:
        # The command line itself, not the prose that also mentions `--arm A+B`.
        return [ln for ln in body.splitlines() if ln.startswith("  --tasks ")]

    without = _report(tmp_path, **three)
    assert "| arm scheduling | not recorded (run predates the orchestration record) |" in without
    assert not any("--sequential" in ln for ln in reproduce_lines(without))

    def write_record(scheduling: str, arms: tuple[str, ...], overlap: float) -> None:
        (tmp_path / RECORD_NAME).write_text(
            json.dumps(
                {
                    "scheduling": scheduling,
                    "arm_naming": ARM_NAMING,
                    "arms": {
                        arm: {
                            "started_at": 0.0,
                            "finished_at": 10.0,
                            "wall_clock_s": 10.0,
                            "trials": 1,
                            "error": "",
                        }
                        for arm in arms
                    },
                    "overlap_s": overlap,
                }
            ),
            encoding="utf-8",
        )

    write_record(SCHEDULING_CONCURRENT, THREE, 1234.4)
    body = _report(tmp_path, **three)
    assert "| arm scheduling | concurrent — 3 arms, 20:34 (1,234 s) overlapping |" in body
    lines = body.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("| deviations |"))
    assert lines[at + 1].startswith("| arm scheduling |"), "the row sits beside deviations"
    assert not any("--sequential" in ln for ln in reproduce_lines(body)), "the default"

    # A sequential run of two or more arms: the reproduce command has to say so, and the
    # spelling it prints must still be one `parse_arms` accepts.
    write_record(SCHEDULING_SEQUENTIAL, ("b", "x"), 0.0)
    two = _report(tmp_path, b=three["b"], x=three["x"])
    assert "| arm scheduling | sequential |" in two
    printed = reproduce_lines(two)
    assert printed and all("--sequential" in ln for ln in printed), printed
    for line in printed:
        assert parse_arms(line.split("--arm ")[1].split()[0])

    # One arm is sequential by definition: no flag, because none is needed to reproduce it.
    write_record(SCHEDULING_SEQUENTIAL, ("x",), 0.0)
    one = _report(tmp_path, x=three["x"])
    assert "| arm scheduling | sequential |" in one
    assert not any("--sequential" in ln for ln in reproduce_lines(one))


def test_the_concurrency_deviation_is_recorded_pre_spend(tmp_path: Path) -> None:
    sentence = scheduling_deviation(THREE, SCHEDULING_CONCURRENT)
    assert sentence

    def deviations(scheduling: str) -> list[str]:
        return _deviations_for(
            arms=THREE,
            scheduling=scheduling,
            layout="mono",
            no_sandbox=False,
            skip_maven=True,
            dry_run=False,
        )

    concurrent = deviations(SCHEDULING_CONCURRENT)
    sequential = deviations(SCHEDULING_SEQUENTIAL)
    assert sentence in concurrent and sentence not in sequential
    assert "`--skip-maven`: no validation gate ran" in concurrent, "the existing entries stay"
    assert sequential == [d for d in concurrent if d != sentence]

    for entries, expected in ((concurrent, True), (sequential, False)):
        _write_run_meta(
            tmp_path,
            started_at=0.0,
            task=TASK,
            corpus=CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=THREE,
            timeouts={},
            deviations=entries,
        )
        meta = json.loads((tmp_path / RUN_META_NAME).read_text(encoding="utf-8"))
        assert (sentence in meta["deviations"]) is expected

    # "Pre-spend" is a property of the per-task function's source order, which no test drives: the
    # single `_write_run_meta` call has to precede the `run_arms` call, so the sentence rides the
    # write a re-render reads. Pinned by AST, the way `test_abx_harness.py` pins the other two
    # mains. The function is `_run_task` (`main` loops over the selected tasks and calls it once
    # per task).
    tree = ast.parse(Path(str(abx_benchmark.__file__)).read_text(encoding="utf-8"))
    main = next(
        fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "_run_task"
    )
    calls = {
        node.func.id: node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("_write_run_meta", "run_arms", "_deviations_for")
    }
    assert set(calls) == {"_write_run_meta", "run_arms", "_deviations_for"}
    assert calls["_deviations_for"] < calls["_write_run_meta"] < calls["run_arms"]


def test_run_meta_records_the_sandbox_image_and_the_corpus_overlay(tmp_path: Path) -> None:
    """The two build-environment facts a re-render cannot rediscover - the image arm
    X's Executer built in and the overlay every corpus worktree carried - ride the single pre-spend
    write, and the report's configuration table and reproduce section print both. A meta without
    the keys renders them as not recorded, never guessed; the re-render reads them
    from the file, so a later report says which JDK the run built under."""
    from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY
    from autonomous_agent.harness.maven import MAVEN_IMAGE

    def write(
        run_dir: Path, sandbox_image: str | None = None, corpus_overlay: str | None = None
    ) -> dict[str, object]:
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_run_meta(
            run_dir,
            started_at=0.0,
            task=TASK,
            corpus=CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=THREE,
            timeouts={},
            deviations=[],
            sandbox_image=sandbox_image,
            corpus_overlay=corpus_overlay,
        )
        loaded: dict[str, object] = json.loads(
            (run_dir / RUN_META_NAME).read_text(encoding="utf-8")
        )
        return loaded

    recorded = write(tmp_path / "run", sandbox_image=MAVEN_IMAGE, corpus_overlay=JAVA21_OVERLAY.id)
    assert recorded["sandbox_image"] == "maven:3.9.9-amazoncorretto-21"
    assert recorded["corpus_overlay"] == "java21"
    bare = write(tmp_path / "bare")
    assert bare["sandbox_image"] is None and bare["corpus_overlay"] is None, "absence is recorded"

    def report(sandbox_image: str | None = None, corpus_overlay: str | None = None) -> str:
        return render_report(
            task=TASK,
            corpus=CORPUS,
            trials={"x": [_usable("x", 2.0)]},
            gate=Gate(enabled=False),
            model="m",
            layout="mono",
            run_id="smoke",
            run_dir=tmp_path,
            artifacts_dir=tmp_path / "artifacts",
            timeouts={"x": 9000},
            deviations=[],
            started_at=0.0,
            arms=("x",),
            sandbox_image=sandbox_image,
            corpus_overlay=corpus_overlay,
        )

    body = report(sandbox_image=MAVEN_IMAGE, corpus_overlay="java21")
    assert "`maven:3.9.9-amazoncorretto-21`" in _row(body, "arm X sandbox image")
    assert "default" in _row(body, "arm X sandbox image"), "the default is named as such"
    assert "`java21`" in _row(body, "corpus overlay")
    reproduce = body.rsplit("**Reproduce.**", 1)[1]
    assert "maven:3.9.9-amazoncorretto-21" in reproduce and "java21" in reproduce
    operators = report(sandbox_image="maven:3.9-eclipse-temurin-21", corpus_overlay="java21")
    assert "operator" in _row(operators, "arm X sandbox image")
    assert "default" not in _row(operators, "arm X sandbox image")
    old = report()
    assert "_not recorded_" in _row(old, "arm X sandbox image")
    assert "_not recorded_" in _row(old, "corpus overlay")

    # The re-render carries both from the file: a journal-only run whose meta names them.
    run_dir = tmp_path / "rerender"
    run_dir.mkdir()
    (run_dir / JOURNAL_NAME).write_text(
        json.dumps(_usable("x", 2.0).as_dict()) + "\n", encoding="utf-8"
    )
    write(run_dir, sandbox_image=MAVEN_IMAGE, corpus_overlay="java21")
    assert _rerender(run_dir, tmp_path / "report.md") == EXIT_RERENDERED
    rendered = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "`maven:3.9.9-amazoncorretto-21`" in _row(rendered, "arm X sandbox image")
    assert "`java21`" in _row(rendered, "corpus overlay")


def test_the_report_ends_with_the_artifacts_section(tmp_path: Path) -> None:
    """The last `##` section is *Artifacts of this execution* - the prompt, the
    worktrees and patches, arm X's documents, the tools used - and the Reproduce footer follows it.
    """
    # The collector finds a patch by convention (`diff-<arm>-<n>.patch`); one on disk is enough
    # for the table to link it. Everything else in this temp run dir is absent, and renders so.
    (tmp_path / "diff-a-1.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")
    body = _report(tmp_path, a=_trial("ok", "a"), b=_trial("ok", "b"), x=_trial("ok", "x"))
    headings = [ln for ln in body.splitlines() if ln.startswith("## ")]
    assert headings[-1] == "## Artifacts of this execution"
    section = body.split("## Artifacts of this execution", 1)[1]
    assert "**Reproduce.**" in section, "the footer follows the section"
    assert "### The prompt every arm received" in section
    assert SAMPLE_TASK.prompt.splitlines()[0] in section
    assert "diff-a-1.patch" in section and "business_to_sa.md" in section
    assert "### Tools and MCP servers used" in section


def test_arm_a_mcp_cells_say_not_granted(tmp_path: Path) -> None:
    """Arm A's MCP cells say what the zero is - Lorekeeper was never granted, and what
    the arm did hold - and never *denied* or *none granted*: nothing was refused (the arm holds the
    other servers), and *denied* is the word for a call the CLI refused, which is
    the `permission denials` row."""
    a = _trial(arm="a", mcp_calls_executed=0)
    a.tool_usage = {
        "by_tool": {"Bash": 3},
        "by_server": {"aws-mcp": {}, "builtin": {"Bash": 3}},
        "first_calls": ["Bash"],
        "lorekeeper_first": None,
        "lorekeeper_denied": True,
        "by_role": None,
    }
    body = _report(
        tmp_path,
        a=a,
        b=_trial(arm="b", mcp_calls_executed=4),
        x=_trial(arm="x", mcp_calls_executed=9),
    )
    assert "**0 — Lorekeeper not granted; aws-mcp granted, not called**" in body
    assert "0 (Lorekeeper not granted)" in body
    assert "arm A was not granted Lorekeeper" in body
    assert "| permission denials |" in body
    for old in ("none granted", "(denied)", "denied calls", "; denied", "holds no server"):
        assert old not in body, old
    # A trial without a usage record (no `tools-<arm>-<n>.json`) still says why.
    body2 = _report(tmp_path, a=_trial(arm="a", mcp_calls_executed=0), b=_trial(arm="b"))
    assert "**0 — Lorekeeper not granted**" in body2


# --- `--tasks` -----------------------------------------------------------------------------
#
# One flag selects one task, several, or every registered one; `main` runs them one after another
# in registry order, each as a complete smoke test through `_run_task`, and answers with the first
# non-zero exit code. The default is the cheapest task.


def test_parse_tasks_default_list_star_and_alias(sample_registry: tuple[Task, Task]) -> None:
    mono, node = sample_registry
    parser = build_parser()
    # Registry order whatever the typed order; spaces around the commas allowed; duplicates dropped.
    listed = parser.parse_args(["--tasks", f"{node.id} , {mono.id},{mono.id}"]).tasks
    assert [t.id for t in listed] == [mono.id, node.id]
    # `*` is every registered task, typed lists a subset.
    assert list(TASKS) == [mono.id, node.id]
    assert parser.parse_args(["--tasks", "*"]).tasks == tuple(TASKS.values())
    assert parser.parse_args(["--tasks", " * "]).tasks == tuple(TASKS.values())
    # `--task` is an alias of the same flag: a reproduce line spelled with it
    # runs (one that names a retired id is refused by name, as `--tasks` is).
    assert parser.parse_args(["--task", node.id]).tasks == (get_task(node.id),)
    help_text = " ".join(parser.format_help().split())
    # The flag's help names the default; argparse may break the id after a hyphen.
    assert "--tasks" in help_text and DEFAULT_TASK in help_text.replace("- ", "-")
    assert "registry order" in help_text and "'*'" in help_text


def test_parse_tasks_refuses_unknown_and_empty(
    sample_registry: tuple[Task, Task],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mono, node = sample_registry
    retired = dataclasses.replace(mono, id="sample-retired-task")
    monkeypatch.setitem(RETIRED_TASKS, retired.id, retired)
    parser = build_parser()
    # A retired task is refused by name, with the note.
    for value in ("nope", f"{mono.id},nope", "", " , ", retired.id):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--tasks", value])
        assert exc.value.code == 2, value
        err = capsys.readouterr().err
        assert mono.id in err and node.id in err, (value, err)
        if value == retired.id:
            assert "retired: frozen text, re-render only" in err, err
    with pytest.raises(argparse.ArgumentTypeError, match="unknown task"):
        parse_tasks("nope")
    with pytest.raises(argparse.ArgumentTypeError, match="at least one"):
        parse_tasks(",")


def test_report_paths_for_one_task_is_the_base_and_many_are_suffixed(
    sample_registry: tuple[Task, Task], tmp_path: Path
) -> None:
    mono, node = sample_registry
    base = tmp_path / REPORT_NAME
    stem = base.stem
    assert report_paths_for(base, (mono,)) == (base,)
    assert report_paths_for(base, tuple(TASKS.values())) == (
        tmp_path / f"{stem}-{mono.id}.md",
        tmp_path / f"{stem}-{node.id}.md",
    )


def test_per_task_suffixes_only_when_the_run_has_several_tasks() -> None:
    assert per_task("t", TASK, many=False) == "t"
    assert per_task("t", TASK, many=True) == f"t-{TASK.id}"


def test_exit_code_for_tasks_is_the_first_non_zero() -> None:
    assert exit_code_for_tasks([]) == 0
    assert exit_code_for_tasks([0, 0]) == 0
    assert exit_code_for_tasks([0, 1]) == 1
    assert exit_code_for_tasks([2, 1]) == 2, "first in run order, not the maximum"
    assert exit_code_for_tasks([1, 3]) == 1
    assert exit_code_for_tasks([4, 4]) == 4, "a dry run of two tasks is still 4"


def test_main_runs_each_task_once_in_registry_order_and_returns_the_first_non_zero(
    sample_registry: tuple[Task, Task],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mono, node = sample_registry
    seen: list[tuple[str, Path, str | None]] = []
    codes = {mono.id: 0, node.id: 1}

    def fake_run_task(args: argparse.Namespace, task: Task, report_path: Path) -> int:
        seen.append((task.id, report_path, args.run_id))
        return codes[task.id]

    monkeypatch.setattr(abx_benchmark, "_run_task", fake_run_task)
    report = tmp_path / "r.md"
    code = abx_benchmark.main(
        [
            "--tasks",
            f"{node.id}, {mono.id}",
            "--report",
            str(report),
            "--run-id",
            "r",
        ]
    )
    assert code == 1
    assert [s[0] for s in seen] == [mono.id, node.id], "registry order"
    assert [s[1] for s in seen] == [tmp_path / f"r-{mono.id}.md", tmp_path / f"r-{node.id}.md"]
    err = capsys.readouterr().err
    assert f"[{mono.id}] task 1 of 2" in err
    assert f"[{node.id}] task 2 of 2" in err
    assert f"[{mono.id}] PASS" in err
    assert f"[{node.id}] FAIL (exit 1)" in err
    # One task: the given report path, no per-task lines, that task's own code.
    seen.clear()
    assert abx_benchmark.main(["--tasks", mono.id, "--report", str(report)]) == 0
    assert seen == [(mono.id, report, None)]
    assert "task 1 of" not in capsys.readouterr().err
    # `*` runs every registered task; a dry run's 4 survives the loop.
    seen.clear()
    monkeypatch.setattr(abx_benchmark, "_run_task", lambda args, task, path: 4)
    assert abx_benchmark.main(["--tasks", "*", "--report", str(report)]) == 4


def test_a_dry_run_over_every_task_gets_one_run_directory_per_task(
    sample_registry: tuple[Task, Task],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real `_run_task`, up to its dry-run exit, once per task: an explicit `--run-id` becomes
    `<id>-<task id>` so the two run directories - and the run-meta each writes pre-spend - do not
    collide. Mirrors `test_lorekeeper_preflight.py`'s arm-A dry run, which spends nothing.
    `*` also reaches the task whose corpus is not the selected one: it is refused before its run
    directory exists (exit 2 for that task, the selected corpus's task ran first), and the run's
    exit code is still the dry run's 4 - the first non-zero."""
    from autonomous_agent.harness.abx_harness import LorekeeperHealth

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True)
    stub_pre_spend_probes(monkeypatch)  # a dry run reaches no probe, and none is left real
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: None)
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)

    code = abx_benchmark.main(
        [
            "--tasks",
            "*",
            "--corpus",
            CORPUS.name,
            "--arm",
            "a",
            "--dry-run",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
        ]
    )

    assert code == 4
    err = capsys.readouterr().err
    for task_id, task in TASKS.items():
        run_dir = tmp_path / "runs" / f"t-{task_id}"
        if task.corpus != CORPUS.name:
            assert not run_dir.exists(), f"{task_id}: a refused task writes no run directory"
            assert f"task {task_id} is written against corpus '{task.corpus}'" in err
            continue
        meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["task"] == task_id


# --- the `complete` cell, the Conclusion clause and the re-render ---------------------------------
#
# A run can end `ok` and PASS while arm X's Developer built only some of its stories. These pin
# the three places the report says so - the executive summary's metrics table, its Conclusion,
# and a `--rerender-from` of a journal whose rows carry no `complete` flag.


def _partial_arm_x() -> Trial:
    """An arm X whose Developer built 2 of 18 stories, as its journal row reads."""
    return _arm_x(False, tasks_planned=117, stories_planned=18, tasks_done=24, stories_built=2)


def _conclusion(body: str) -> str:
    lines = [ln for ln in body.splitlines() if ln.startswith("**Conclusion.**")]
    assert len(lines) == 1, lines
    return lines[0]


def test_the_complete_cell_has_its_four_readings() -> None:
    assert complete_cell(_arm_x(True, tasks_planned=117, stories_planned=18)) == "yes"
    assert complete_cell(_partial_arm_x()) == "no (24/117 tasks, 2/18 stories)"
    # A figure the record did not carry is a `?`, never a 0 - a 0 would say "built nothing".
    blank = _arm_x(False, tasks_planned=117, stories_planned=18)
    assert complete_cell(blank) == "no (?/117 tasks, ?/18 stories)"
    # The agent arms have no plan to be complete against.
    for arm in ("a", "b"):
        assert complete_cell(_trial("ok", arm=arm)) == "n/a (no plan)"
    # `None` is "this row cannot say", whatever the trial's status.
    assert complete_cell(_trial("ok", arm="x")) == "not recorded"
    assert complete_cell(_trial("timeout", arm="x")) == "not recorded"


def test_the_metrics_table_carries_the_complete_row_and_keeps_its_width(tmp_path: Path) -> None:
    body = _report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0), x=_partial_arm_x())
    lines = body.splitlines()
    row = _row(body, "complete")
    assert row.startswith(
        "| complete | n/a (no plan) | n/a (no plan) | no (24/117 tasks, 2/18 stories) |"
    ), row
    # Right after `invariant held`, the row it is modelled on ...
    held = _row(body, "invariant held")
    assert lines[lines.index(held) + 1] == row
    # ... as wide as that row and as `over-reach`, with `—` in both Δ cells: not a quantity.
    assert row.count("|") == held.count("|") == _row(body, "over-reach").count("|")
    assert row.endswith("| — | — |"), row
    # The other two readings, in the two-arm table (one Δ column).
    yes = _report(tmp_path, b=_usable("b", 2.0), x=_arm_x(True, tasks_planned=3, stories_planned=1))
    assert _row(yes, "complete") == "| complete | n/a (no plan) | yes | — |"
    unrecorded = _report(tmp_path, b=_usable("b", 2.0), x=_arm_x(None))
    assert _row(unrecorded, "complete") == "| complete | n/a (no plan) | not recorded | — |"


def test_the_conclusion_names_a_partial_arm_x_in_words_after_the_completion_clause(
    tmp_path: Path,
) -> None:
    clause = "; arm X completed its run but built 2 of 18 stories (24 of 117 tasks): not complete"
    # Two arms, a gate that did not both run and come back clean: the bold "Both arms completed" form.
    dirty = _conclusion(_report(tmp_path, b=_usable("b", 2.0), x=_partial_arm_x()))
    assert f"Both arms completed{clause}, " in dirty, dirty
    # Two arms, clean gate: the "instrument works end to end" form.
    b_clean, x_clean = _usable("b", 2.0), _partial_arm_x()
    b_clean.score.gate_ran = x_clean.score.gate_ran = True
    clean = _conclusion(_report(tmp_path, b=b_clean, x=x_clean))
    assert f"on both arms: both completed{clause}, both passed a gate that ran" in clean, clean
    # Three arms.
    three = _conclusion(
        _report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0), x=_partial_arm_x())
    )
    assert f"all three arms completed{clause}, " in three, three


def test_the_conclusion_names_a_complete_arm_x_and_its_plan(tmp_path: Path) -> None:
    clause = "; arm X completed its run and its plan: 18 of 18 stories"

    def whole() -> Trial:
        return _arm_x(True, tasks_planned=117, stories_planned=18, tasks_done=117, stories_built=18)

    two = _conclusion(_report(tmp_path, b=_usable("b", 2.0), x=whole()))
    assert f"Both arms completed{clause}, " in two, two
    three = _conclusion(_report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0), x=whole()))
    assert f"all three arms completed{clause}, " in three, three
    for sentence in (two, three):
        assert "not complete" not in sentence and "not recorded" not in sentence, sentence


def test_the_conclusion_is_silent_when_arm_x_has_no_flag_or_did_not_complete(
    tmp_path: Path,
) -> None:
    """A `None` flag is not a finding for the one quotable sentence - the metrics table's `complete`
    cell already reads `not recorded` - and an arm X that did not complete its run has no completion
    to name. Both leave the Conclusion byte-identical to the sentence without the clause, so a
    report whose rows carry no flag re-renders unchanged."""
    assert completion_clause(_arm_x(None)) == ""
    # `None`, in the three shapes the sentence takes: each is the sentence without the clause, verbatim.
    dirty = _report(tmp_path, b=_usable("b", 2.0), x=_arm_x(None))
    assert _conclusion(dirty).startswith(
        "**Conclusion.** **Both arms completed, the task declares no invariant and neither has a "
        "gate that both ran and came back clean** — see"
    ), _conclusion(dirty)
    b_clean, x_clean = _usable("b", 2.0), _arm_x(None)
    b_clean.score.gate_ran = x_clean.score.gate_ran = True
    clean = _report(tmp_path, b=b_clean, x=x_clean)
    assert (
        "The instrument works end to end on both arms: both completed, both passed a gate that "
        "ran; the task declares no invariant." in _conclusion(clean)
    ), _conclusion(clean)
    three = _report(tmp_path, a=_usable("a", 1.0), b=_usable("b", 2.0), x=_arm_x(None))
    assert _conclusion(three).startswith(
        "**Conclusion.** **all three arms completed, the task declares no invariant, and **no** arm "
        "came back clean from a gate that ran.** See"
    ), _conclusion(three)
    # An arm X that did not complete its run: the wording carries no clause, whatever its flag and
    # figures say about how far it got.
    timed_out = _partial_arm_x()
    timed_out.status = "timeout"
    assert completion_clause(timed_out) == ""
    truncated = _report(tmp_path, b=_usable("b", 2.0), x=timed_out)
    assert "arm X (timeout) did not complete" in truncated
    for body in (dirty, clean, three, truncated):
        assert "plan completion" not in body and "arm X completed its run" not in body
    # And the clause is arm X's alone.
    assert completion_clause(_usable("b", 2.0)) == ""


def test_a_rerender_derives_complete_from_the_recorded_plan_and_leaves_the_journal_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A journal row without `complete` loads as `None`; the re-render re-derives it, and
    the four figures, from `aa-runs/<name>/tasks.json` under the run directory being rendered - never
    from the absolute path the row recorded, which names the box and the day the run happened - and in
    memory only: the journal is the record of what the harness knew when the money was spent."""
    run_dir = tmp_path / "smoketest-synthetic"
    plan = run_dir / "aa-runs" / "t-x-1"
    plan.mkdir(parents=True)
    tasks = [
        {"id": "T1", "done": True, "story_ids": ["S-1"]},
        {"id": "T2", "done": True, "story_ids": ["S-1"]},
        {"id": "T3", "done": False, "story_ids": ["S-2"]},
    ]
    (plan / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    # The recorded absolute path holds a *different* plan, every task done: reading it would say `yes`.
    moved = tmp_path / "where-the-run-was" / "aa-runs" / "t-x-1"
    moved.mkdir(parents=True)
    (moved / "tasks.json").write_text(json.dumps({"tasks": tasks[:2]}), encoding="utf-8")
    x = _arm_x(None, tasks_planned=3, stories_planned=2)
    x.artifacts = {"aa_run_dir": str(moved), "worktree": "wt-x-1"}
    row = x.as_dict()
    del row["complete"]  # a journal row that carries no flag
    journal = run_dir / JOURNAL_NAME
    journal.write_text(
        json.dumps(_usable("b", 2.0).as_dict()) + "\n" + json.dumps(row) + "\n", encoding="utf-8"
    )
    _write_run_meta(
        run_dir,
        started_at=0.0,
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        gate=Gate(enabled=False),
        model="us.anthropic.claude-fable-5-1",
        layout="multirepo",
        arms=("b", "x"),
        timeouts={"b": 1800, "x": 3900},
        deviations=[],
    )
    before = journal.read_bytes()
    report = tmp_path / "report.md"
    assert _rerender(run_dir, report) == EXIT_RERENDERED == 5
    body = report.read_text(encoding="utf-8")
    assert "| no (2/3 tasks, 1/2 stories) |" in _row(body, "complete"), _row(body, "complete")
    assert (
        "; arm X completed its run but built 1 of 2 stories (2 of 3 tasks): not complete"
        in _conclusion(body)
    )
    assert journal.read_bytes() == before
    # The per-arm flag is on the re-render's own stderr line too.
    err = capsys.readouterr().err
    assert "no (2/3 tasks, 1/2 stories)" in err, err


# --- the flow document ---------------------------------------------------------------------------


def test_the_flow_document_helper_writes_beside_the_journal_and_names_the_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`_write_flow_document(run_dir)` writes `ABX_BENCHMARK_FLOW.md` into the run directory, returns the
    path and prints `flow: <path>` to stderr — the line an operator reads beside `report:`."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / JOURNAL_NAME).write_text(
        json.dumps({"task_id": TASK.id, "arm": "x", "trial": 1, "status": "ok"}) + "\n",
        encoding="utf-8",
    )
    written = abx_benchmark._write_flow_document(run_dir)
    assert written == run_dir / FLOW_NAME and written.exists()
    assert "## Arm X" in written.read_text(encoding="utf-8")
    assert f"flow: {written}" in capsys.readouterr().err


def test_a_flow_document_failure_cannot_change_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The document is written after the report and outside the verdict's path: a `write_flow` that raises
    is reported on stderr and swallowed, so a smoke test's exit code is never that of its flow document.
    """

    def boom(run_dir: Path, **kwargs: object) -> Path:
        raise RuntimeError("boom")

    monkeypatch.setattr(abx_benchmark, "write_flow", boom)
    assert abx_benchmark._write_flow_document(tmp_path) is None
    err = capsys.readouterr().err
    assert "flow: not written" in err and "RuntimeError: boom" in err


def test_rerender_leaves_the_flow_document_beside_the_report(tmp_path: Path) -> None:
    """`--rerender-from` rewrites the report and the flow document from the same journal; every arm the
    journal holds gets its section, in arm order."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = [
        json.dumps(
            {
                "task_id": TASK.id,
                "arm": arm,
                "trial": 1,
                "status": "ok",
                "arm_naming": ARM_NAMING,
                "metrics": {"wall_clock_s": 100.0 * n, "usage": {"billed_tokens": 1_000 * n}},
            }
        )
        for n, arm in enumerate(("a", "b", "x"), start=1)
    ]
    (run_dir / JOURNAL_NAME).write_text("\n".join(rows) + "\n", encoding="utf-8")
    # The re-render refuses a run without its `run-meta.json` (it will not guess the task, the corpus or
    # the start), so the fixture carries the keys a real one holds.
    (run_dir / "run-meta.json").write_text(
        json.dumps(
            {
                "task": TASK.id,
                "corpus": CORPUS.name,
                "started_at": 1_790_000_000.0,
                "arms": ["a", "b", "x"],
                "arm_naming": ARM_NAMING,
                "timeouts": {"a": 5400, "b": 5400, "x": 9000},
                "model": "m",
                "layout": "mono",
                "gate_enabled": False,
            }
        ),
        encoding="utf-8",
    )
    assert abx_benchmark._rerender(run_dir, tmp_path / "report.md") == EXIT_RERENDERED
    flow = run_dir / FLOW_NAME
    assert flow.exists(), "the re-render must leave the flow document beside the journal"
    body = flow.read_text(encoding="utf-8")
    assert body.index("## Arm A") < body.index("## Arm B") < body.index("## Arm X")
    # A flowchart and a gantt per arm, and every gantt is followed
    # by its colour legend, so the document ends with the last legend's time-source sentence.
    assert (
        body.count("```mermaid") == 6
    ), "a flow chart and a gantt per arm, consecutive, at the bottom"
    assert (
        body.rstrip().splitlines()[-1].startswith("Where the times come from:")
    ), "the last gantt's legend is the last thing in the document"


def test_both_report_writers_write_the_flow_document_after_the_report() -> None:
    """`_run_task` and `_rerender` each call `_write_flow_document(run_dir)` after their
    `render_report(` — pinned on the source, the way this file pins `_run_task`'s other obligations, because
    driving the real `_run_task` needs a corpus, a gate and a container the tests do not have."""
    for func in (abx_benchmark._run_task, abx_benchmark._rerender):
        source = inspect.getsource(func)
        assert (
            "_write_flow_document(run_dir)" in source
        ), f"{func.__name__} must write the flow document"
        assert source.index("render_report(") < source.index(
            "_write_flow_document(run_dir)"
        ), f"{func.__name__} writes the report first, then the flow document"


# --- the store preflight --------------------------------------------------------------------------
#
# An arm-B trial whose in-image Lorekeeper server dies at startup on the store bucket
# (`AccessDenied`) would still be paid for and journalled `ok`. The probe
# (`arm_store_probe`) starts the arm image with the grounded trial's environment and asks the server
# to answer `initialize`; these pin where the smoke test runs it - once per run, right after the
# canary, before the gate and before `run-meta.json` - and what it does with the verdict. Every drive
# stubs the earlier preflights the way the canary tests do, fakes the store credentials at the
# `arm_credentials` seam and drives `store_probe_runner` with a fake, so nothing here reaches boto3,
# docker or IMDS. Every fixture secret is a recognisable dummy, so "not in stderr" is a real check.


def _dummy(*parts: str) -> str:
    """A fixture value from its parts: recognisable in a message, never a credential."""
    return "-".join(parts)


_STORE_KEY_ID = "AKIAFIXTURESTOREKEYID"
_STORE_SECRET = _dummy("fixture", "store", "secret", "0123456789abcdefghijklmnopqrstuvwxyz")
_STORE_TOKEN = "fixture-store-token-" + "T" * 120
_STORE_IDENTITY: dict[str, str] = {
    "LOREKEEPER_AWS_ACCESS_KEY_ID": _STORE_KEY_ID,
    "LOREKEEPER_AWS_SECRET_ACCESS_KEY": _STORE_SECRET,
    "LOREKEEPER_AWS_SESSION_TOKEN": _STORE_TOKEN,
}
_BUCKET = "lorekeeper-000000000000-kb"
_PROFILE = "lorekeeper"
_IDENTITY_SOURCE = f"profile {_PROFILE!r} ({STORE_PROFILE_ENV})"
_RESULT_LINE = json.dumps(
    {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}},
    separators=(",", ":"),
)
#: The `tools/list` result the probe requires: every read tool advertised.
_TOOLS_LINE = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"tools": [{"name": name} for name in sorted(LOREKEEPER_READ_TOOLS)]},
    },
    separators=(",", ":"),
)
_ANSWERED = _RESULT_LINE + "\n" + _TOOLS_LINE + "\n"
#: A server that died on the bucket, the token in a frame the tail keeps (so it must be redacted).
_ACCESS_DENIED = (
    f'  File "boto.py", line 1, in _send  # token={_STORE_TOKEN}\n'
    "botocore.exceptions.ClientError: An error occurred (AccessDenied) when calling the "
    "ListObjectsV2 operation: User is not authorized to perform: s3:ListBucket on resource: "
    f"arn:aws:s3:::{_BUCKET}\n"
)


#: The pre-spend calls of `_run_task` whose order is pinned by AST, in the order pinned.
_PRE_SPEND_CALLS = (
    "canary_preflight",
    "imds_preflight",
    "store_preflight",
    "credential_preflight",
    "Gate",
    "_write_run_meta",
)


class _Spent(Exception):
    """Raised by a stand-in `run_arms`: every preflight let the run through to the first trial."""


def _env_of(argv: Sequence[str]) -> dict[str, str]:
    """The `-e KEY=VALUE` pairs of a `docker run` argv as a mapping."""
    return launch_env_of(argv)


def _store_drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    arms: str = "a+b",
    bucket: str | None = _BUCKET,
    probe: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
    store: Callable[..., dict[str, str]] | None = None,
    credential_preflight: Callable[..., Any] | None = None,
) -> int:
    """`abx_benchmark.main` on `arms` with `--skip-maven`: every preflight before the store probe
    stubbed (corpus, runtime, Lorekeeper health, the other servers, the canary) the way the canary
    tests stub theirs; the store keys and the store profile on the process environment (`bucket`
    `None` names no store); the store credentials faked at the `arm_credentials` seam (`store`, else
    the fixture identity); the probe driven by `probe` (else a fake that fails the test if the probe
    runs at all); `run_arms` raises `_Spent`, and no trial can run."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: "docker")
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    clean = CanaryVerdict(ok=True, readable=(), unreadable=("/x",), bwrap="failed: no userns")
    monkeypatch.setattr(abx_benchmark, "canary_preflight", lambda *a, **k: clean)
    # The IMDS preflight sits between the canary and the store probe; these
    # tests are about the store, so it reads closed - built lazily.
    monkeypatch.setattr(
        abx_benchmark, "imds_preflight", lambda *a, **k: _imds_closed_verdict(), raising=False
    )
    # The credential horizon after the store probe is the real
    # `credential_preflight` on fake sessions unless the caller hands its own wrapper
    # (`_horizon_drive`), so no drive freezes the box's session or reads its clock.
    if credential_preflight is None:
        credential_preflight_with_fakes(monkeypatch)
    else:
        monkeypatch.setattr(abx_benchmark, "credential_preflight", credential_preflight)
    for key, value in (
        ("LOREKEEPER_AWS_REGION", "eu-west-1"),
        (STORE_PROFILE_ENV, _PROFILE),
        ("AWS_REGION", "eu-west-1"),
        ("AA_ARM_IMAGE", "aa-arm:test"),
    ):
        monkeypatch.setenv(key, value)
    if bucket is None:
        monkeypatch.delenv("LOREKEEPER_S3_KB_BUCKET", raising=False)
    else:
        monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", bucket)
    for key in ("LOREKEEPER_S3_VECTOR_BUCKET", "LOREKEEPER_LOCAL_KB_DIR"):
        monkeypatch.delenv(key, raising=False)

    def fixture_identity(env: Mapping[str, str], **kwargs: object) -> dict[str, str]:
        return dict(_STORE_IDENTITY)

    monkeypatch.setattr(arm_credentials, "store_credentials", store or fixture_identity)

    def never_probe(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"the store probe ran: {argv}")

    monkeypatch.setattr(abx_benchmark, "store_probe_runner", probe or never_probe)

    def no_trial(*args: object, **kwargs: object) -> None:
        raise AssertionError("a trial ran")

    def spent(*args: object, **kwargs: object) -> None:
        raise _Spent

    monkeypatch.setattr(abx_benchmark, "run_trial", no_trial)
    monkeypatch.setattr(abx_benchmark, "run_arms", spent)
    return abx_benchmark.main(
        [
            *LAUNCH,
            "--arm",
            arms,
            "--layout",
            "mono",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
            *extra,
        ]
    )


def test_the_store_probe_refuses_a_grounded_run_before_any_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that does not answer `initialize` refuses the run with `EXIT_PREFLIGHT` naming the
    server command, the bucket and the identity source, before the baseline and before run-meta;
    the probe carried exactly the grounded trial's environment; a store identity that cannot be
    resolved, or a shell naming no store, is the same refusal - a return, never a traceback."""
    runs = tmp_path / "runs"
    seen: list[list[str]] = []
    slept: list[float] = []

    def dying_server(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(argv if isinstance(argv, list) else list(argv))
        return processes.completed(list(argv), 1, stdout="", stderr=_ACCESS_DENIED)

    # An attempt that ends without a `tools/list` result is retried once, after
    # `RETRY_DELAY_S` - injected here so the test never waits.
    monkeypatch.setattr(abx_benchmark, "store_probe_sleep", slept.append)
    code = _store_drive(tmp_path, monkeypatch, probe=dying_server)
    err = capsys.readouterr().err

    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert len(seen) == 2 and seen[0] == seen[1], "once per run plus the one retry, never per trial"
    assert slept == [RETRY_DELAY_S], "the retry waited exactly once"
    assert "first attempt:" in err, "the refusal quotes the first attempt"
    assert "store probe: REFUSED" in err, err
    assert shlex.join(LOREKEEPER_SERVER_COMMAND) in err, "the refusal names the server"
    assert f"against bucket {_BUCKET}" in err, "the refusal names the bucket"
    assert f"as {_IDENTITY_SOURCE}" in err, "the refusal names the identity source"
    assert "AccessDenied" in err and "no trial starts" in err
    assert _STORE_TOKEN not in err and _STORE_SECRET not in err, "no credential value on stderr"
    assert err.index("canary: ok") < err.index("store probe:"), "right after the canary"
    assert not (runs / "t" / RUN_META_NAME).exists(), "refused before run-meta"

    # The container is the trial's: hardened, no mount, the arm image, named for the run - and its
    # environment is exactly what `container_env` builds for the grounded trial with no trial
    # credentials: the store keys and the store identity ride; no `AWS_ACCESS_KEY_ID` does.
    argv = seen[0]
    assert argv[:3] == ["docker", "run", "--rm"] and "--read-only" in argv and "-v" not in argv
    assert argv[argv.index("--name") + 1] == "aa-store-probe-t"
    assert "aa-arm:test" in argv
    env = _env_of(argv)
    assert env == container_env(
        credentials=None,
        region="eu-west-1",
        model_id=env["ANTHROPIC_DEFAULT_FABLE_MODEL"],
        lorekeeper={
            "LOREKEEPER_S3_KB_BUCKET": _BUCKET,
            "LOREKEEPER_AWS_REGION": "eu-west-1",
            **_STORE_IDENTITY,
        },
    )
    assert "AWS_ACCESS_KEY_ID" not in env and "AWS_SECRET_ACCESS_KEY" not in env

    # No store identity: refused naming the identity source, no container started, no run-meta.
    def no_identity(env: Mapping[str, str], **kwargs: object) -> dict[str, str]:
        raise CredentialsUnavailable(
            f"no AWS credentials for the Lorekeeper store: {_IDENTITY_SOURCE} resolved none."
        )

    code = _store_drive(tmp_path, monkeypatch, store=no_identity)
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert "store probe: REFUSED" in err and _IDENTITY_SOURCE in err and "resolved none" in err
    assert not (runs / "t" / RUN_META_NAME).exists()

    # A shell naming no store: the harness's own refusal, in the variables' names, no probe.
    code = _store_drive(tmp_path, monkeypatch, bucket=None)
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert "LOREKEEPER_S3_KB_BUCKET" in err
    assert not (runs / "t" / RUN_META_NAME).exists()


def test_the_store_probe_runs_only_for_a_grounded_arm_and_is_recorded_in_run_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that answers lets the run through to `run_arms` with `store_probe: ok` in run-meta;
    a selection without arm B and a `--dry-run` start no container and record `not run`; and the
    call sits between the canary and the gate in `_run_task`, before the single run-meta write."""
    runs = tmp_path / "runs"
    seen: list[list[str]] = []

    def answering_server(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(argv if isinstance(argv, list) else list(argv))
        return processes.completed(
            list(argv), 0, stdout=_ANSWERED, stderr="INFO serving MCP over stdio\n"
        )

    def meta() -> dict[str, object]:
        loaded: dict[str, object] = json.loads(
            (runs / "t" / RUN_META_NAME).read_text(encoding="utf-8")
        )
        return loaded

    with pytest.raises(_Spent):
        _store_drive(tmp_path, monkeypatch, probe=answering_server)
    err = capsys.readouterr().err
    assert len(seen) == 1, "once per run"
    assert "store probe: ok" in err and _BUCKET in err and _IDENTITY_SOURCE in err, err
    assert meta()["store_probe"] == "ok"

    # Arm B not selected: nothing to probe - the drive's default runner fails the test if it runs.
    with pytest.raises(_Spent):
        _store_drive(tmp_path, monkeypatch, "--no-sandbox", arms="a+x")
    assert "store probe" not in capsys.readouterr().err
    assert meta()["store_probe"] == "not run"

    # `--dry-run` skips it as it skips the canary: nothing is started, and run-meta says so.
    assert _store_drive(tmp_path, monkeypatch, "--dry-run") == 4
    assert "store probe" not in capsys.readouterr().err
    assert meta()["store_probe"] == "not run"

    # The writer records what it is given, and `None` when it is given nothing, never a guess.
    (tmp_path / "bare").mkdir()
    _write_run_meta(
        tmp_path / "bare",
        started_at=0.0,
        task=TASK,
        corpus=CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=THREE,
        timeouts={},
        deviations=[],
    )
    bare = json.loads((tmp_path / "bare" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert bare["store_probe"] is None
    assert bare["credential_horizon"] is None, "a meta from before the check (AA-220)"

    # Pinned by AST, the way the pre-spend order is: in `_run_task` the probe follows the canary,
    # the credential horizon follows the probe, and both precede the gate and the single
    # run-meta write.
    tree = ast.parse(Path(str(abx_benchmark.__file__)).read_text(encoding="utf-8"))
    run_task = next(
        fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "_run_task"
    )
    calls = {
        node.func.id: node.lineno
        for node in ast.walk(run_task)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _PRE_SPEND_CALLS
    }
    assert set(calls) == set(_PRE_SPEND_CALLS)
    assert (
        calls["canary_preflight"]
        < calls["imds_preflight"]
        < calls["store_preflight"]
        < calls["credential_preflight"]
        < calls["Gate"]
        < calls["_write_run_meta"]
    )


#
# --- the frozen sessions are checked against the agent-arm cap --------------------------------------
#
# A trial freezes the session it is launched with, so a session that expires before the agent-arm
# cap ends a paid trial on `403 The security token included in the request is expired`.
# These pin `credential_preflight` - which sessions it labels, and
# how - and where `_run_task` runs it: right after the store probe, before the gate and before
# run-meta, only when an agent arm is selected and not on `--dry-run`, with the largest selected
# agent-arm cap as the horizon. Every session is a fake from `test_arm_credentials.py`, and `_run_task`
# is driven through a wrapper that hands the real `credential_preflight` those fakes, so nothing here
# builds a boto3 session or reaches IMDS. Every fixture secret is a recognisable dummy.

_ROLE_ARN = "arn:aws:iam::123456789012:role/aa-arm-trial"
_BEDROCK_KEY_ID = "ASIAHORIZONBEDROCK"
_BEDROCK_SECRET = _dummy("horizon", "bedrock", "secret", "0a1b2c")
_BEDROCK_TOKEN = _dummy("horizon", "bedrock", "token", "3d4e5f")
_HORIZON_STORE_KEY_ID = "ASIAHORIZONSTORE"
_HORIZON_STORE_SECRET = _dummy("horizon", "store", "secret", "6a7b8c")
_HORIZON_STORE_TOKEN = _dummy("horizon", "store", "token", "9d0e1f")
_HORIZON_SECRETS = (
    _BEDROCK_KEY_ID,
    _BEDROCK_SECRET,
    _BEDROCK_TOKEN,
    _HORIZON_STORE_KEY_ID,
    _HORIZON_STORE_SECRET,
    _HORIZON_STORE_TOKEN,
)
#: A session valid for 12:24:56 after `T2041_LAUNCH`, well past the 8 h cap.
_LONG = datetime(2026, 9, 26, 9, 6, 15, tzinfo=UTC)
#: `_LONG` lies *before* `T1759_NOW`, so a drive at `now=T1759_NOW`
#: needs sessions long on that clock - twelve hours past it, like `_preflight_fakes`' default.
_T1759_LONG = T1759_NOW + timedelta(hours=12)
#: The identities the preflight records: profiles and roles, never values.
_BEDROCK_IDENTITY = "profile default"
_ASSUMED_IDENTITY = "assumed per trial"
_STORE_IDENTITY_LABEL = f"profile {_PROFILE!r}"


def _bedrock_session(expiry: datetime | None) -> FakeSession:
    """The harness's default session, expiring at `expiry` (`None` = never)."""
    return FakeSession(
        FakeCredentials(Frozen(_BEDROCK_KEY_ID, _BEDROCK_SECRET, _BEDROCK_TOKEN), expiry)
    )


def _store_session(expiry: datetime | None) -> FakeSession:
    """The `lorekeeper` profile's session, expiring at `expiry` (`None` = never)."""
    return FakeSession(
        FakeCredentials(
            Frozen(_HORIZON_STORE_KEY_ID, _HORIZON_STORE_SECRET, _HORIZON_STORE_TOKEN), expiry
        )
    )


def _assert_no_horizon_secret(text: str) -> None:
    for secret in _HORIZON_SECRETS:
        assert secret not in text, "a credential value reached the output"


def _answering_server(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """A store probe whose in-image server answers `initialize`: the store preflight passes."""
    return processes.completed(
        list(argv), 0, stdout=_ANSWERED, stderr="INFO serving MCP over stdio\n"
    )


def _horizon_drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    arms: str = "a+b",
    bedrock: FakeSession | None = None,
    store: FakeSession | None = None,
    now: datetime = T2041_LAUNCH,
    asked: list[dict[str, Any]] | None = None,
) -> int:
    """`_store_drive` with an answering store probe and the real `credential_preflight` handed fake
    sessions: `bedrock` as the default session, `store` as the `lorekeeper` profile's through the
    injected factory (each a long session unless given), the clock at `now` (`T2041_LAUNCH`) -
    through a wrapper on the module attribute `_run_task` looks up, which also records every call's
    keywords in `asked`. `AA_ARM_ROLE_ARN` is cleared, so the bedrock label is the default
    session's. `_Spent` propagates as it does from `_store_drive`."""
    real = credential_preflight
    default = bedrock if bedrock is not None else _bedrock_session(_LONG)
    factory = FakeSessionFactory(store if store is not None else _store_session(_LONG))

    def with_fakes(env: Mapping[str, str], **kwargs: Any) -> HorizonVerdict:
        if asked is not None:
            asked.append(dict(kwargs))
        return real(env, session=default, session_factory=factory, now=now, **kwargs)

    monkeypatch.delenv(ARM_ROLE_ARN_ENV, raising=False)
    return _store_drive(
        tmp_path,
        monkeypatch,
        *extra,
        arms=arms,
        probe=_answering_server,
        credential_preflight=with_fakes,
    )


def test_credential_preflight_labels_the_sessions_it_checks() -> None:
    """The `(label, identity, expiry)` triples `credential_horizon` judges. A role set ->
    `bedrock` is `assumed per trial` with no expiry and never short, the default session unasked;
    arm `a` only -> no `store` label; arm `b` with `LOREKEEPER_AWS_PROFILE=lorekeeper` -> `store
    (profile 'lorekeeper')` from the injected factory, called once with `profile_name="lorekeeper"`;
    an injected `store_session` is used as it is; no profile -> both labels on the default session.
    Identities name profiles and roles, never values, and no output carries one."""
    bedrock = _bedrock_session(_LONG)
    store = _store_session(T2041_EXPIRY)
    factory = FakeSessionFactory(store)

    # A role assumed per trial lives exactly as long as the cap: recorded, never checked.
    verdict = credential_preflight(
        {ARM_ROLE_ARN_ENV: _ROLE_ARN},
        arms=("a",),
        horizon_s=28_800,
        session=bedrock,
        session_factory=factory,
        now=T2041_LAUNCH,
    )
    assert verdict.sessions == (("bedrock", _ASSUMED_IDENTITY, None),)
    assert verdict.ok and verdict.short == ()
    assert bedrock.asked == 0, "the default session is not consulted when a role is named"
    assert factory.calls == [], "no store label without arm B"

    # Arm A only, no role: the default session under the bedrock label, and nothing else.
    verdict = credential_preflight(
        {},
        arms=("a",),
        horizon_s=28_800,
        session=bedrock,
        session_factory=factory,
        now=T2041_LAUNCH,
    )
    assert verdict.sessions == (("bedrock", _BEDROCK_IDENTITY, _LONG),)
    assert verdict.ok and factory.calls == []

    # Arm B with a profile: the store label from the factory, called once with the profile's name -
    # and the `T2041_EXPIRY` store expiry is short under the 8 h cap, named as the store, no value anywhere.
    verdict = credential_preflight(
        {STORE_PROFILE_ENV: _PROFILE},
        arms=("a", "b"),
        horizon_s=28_800,
        session=bedrock,
        session_factory=factory,
        now=T2041_LAUNCH,
    )
    assert verdict.sessions == (
        ("bedrock", _BEDROCK_IDENTITY, _LONG),
        ("store", _STORE_IDENTITY_LABEL, T2041_EXPIRY),
    )
    assert factory.calls == [{"profile_name": _PROFILE}]
    assert not verdict.ok and verdict.short == (("store", _STORE_IDENTITY_LABEL, T2041_EXPIRY),)
    refusal = verdict.refusal()
    assert (
        f"the store session ({_STORE_IDENTITY_LABEL}) expires at 21:11:00Z, 0:29:41 from now"
        in (refusal)
    )
    for output in (refusal, verdict.line(), json.dumps(verdict.record())):
        _assert_no_horizon_secret(output)

    # An injected store session is used as it is, named for the profile the shell names; the
    # factory is not consulted. 0:29:41 covers a 25-minute cap.
    factory.calls.clear()
    verdict = credential_preflight(
        {STORE_PROFILE_ENV: _PROFILE},
        arms=("b",),
        horizon_s=1_500,
        session=bedrock,
        store_session=store,
        session_factory=factory,
        now=T2041_LAUNCH,
    )
    assert verdict.sessions[1] == ("store", _STORE_IDENTITY_LABEL, T2041_EXPIRY)
    assert factory.calls == [] and verdict.ok

    # No profile: one session under two labels - the default session is the store's too.
    verdict = credential_preflight(
        {},
        arms=("b",),
        horizon_s=28_800,
        session=bedrock,
        session_factory=factory,
        now=T2041_LAUNCH,
    )
    assert verdict.sessions == (
        ("bedrock", _BEDROCK_IDENTITY, _LONG),
        ("store", _BEDROCK_IDENTITY, _LONG),
    )
    assert factory.calls == [] and verdict.ok

    # A session holding no credentials is the leaf's error, naming the source and no value.
    with pytest.raises(CredentialsUnavailable, match="no AWS credentials to read an expiry from"):
        credential_preflight({}, arms=("a",), horizon_s=28_800, session=FakeSession(None))


def test_a_short_frozen_session_refuses_the_run_before_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The default session 0:29:41 from expiry under an 8 h cap is
    `EXIT_PREFLIGHT` with `refusal()` on stderr right after the store probe, no `Gate` built and no
    run-meta written; a short store session is the same refusal naming the store; a session holding
    no credentials is a printed refusal, never a traceback; two long sessions print `line()` and
    record `record()` as run-meta's `credential_horizon`; arm X only and `--dry-run` check nothing
    and record `not run`. No credential value reaches stderr or the meta."""
    runs = tmp_path / "runs"
    built: list[Gate] = []

    class RecordingGate(Gate):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            built.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(abx_benchmark, "Gate", RecordingGate)

    def meta() -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads(
            (runs / "t" / RUN_META_NAME).read_text(encoding="utf-8")
        )
        return loaded

    cap = ("--agent-timeout", "28800")
    code = _horizon_drive(tmp_path, monkeypatch, *cap, bedrock=_bedrock_session(T2041_EXPIRY))
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert "frozen credentials: REFUSED before any container started" in err, err
    assert (
        f"the bedrock session ({_BEDROCK_IDENTITY}) expires at 21:11:00Z, 0:29:41 from now" in err
    )
    assert "capped at 8:00:00 (--agent-timeout 28800)" in err, "the cap and its flag"
    assert "isengardcli credentials --nocache" in err, "the remedy is named"
    assert "the store session" not in err, "only the short session is named"
    assert err.index("store probe: ok") < err.index(
        "frozen credentials: REFUSED"
    ), "after the probe"
    assert built == [], "refused before the gate is built"
    assert not (runs / "t" / RUN_META_NAME).exists(), "refused before run-meta"
    _assert_no_horizon_secret(err)

    # A short store session: the same refusal, naming the store and not the bedrock session.
    code = _horizon_drive(tmp_path, monkeypatch, *cap, store=_store_session(T2041_EXPIRY))
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert (
        f"the store session ({_STORE_IDENTITY_LABEL}) expires at 21:11:00Z, 0:29:41 from now"
        in (err)
    )
    assert "the bedrock session" not in err
    assert built == [] and not (runs / "t" / RUN_META_NAME).exists()
    _assert_no_horizon_secret(err)

    # No credentials to read an expiry from: the leaf's error, printed as a refusal, no traceback.
    code = _horizon_drive(tmp_path, monkeypatch, *cap, bedrock=FakeSession(None))
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_PREFLIGHT, err
    assert "frozen credentials: REFUSED" in err and "no AWS credentials to read an expiry" in err
    assert "Traceback" not in err and built == []

    # Two long sessions: the line on stderr after the probe, the gate built, the verdict recorded.
    with pytest.raises(_Spent):
        _horizon_drive(tmp_path, monkeypatch, *cap)
    err = capsys.readouterr().err
    assert (
        f"frozen credentials: ok - bedrock ({_BEDROCK_IDENTITY}) expires 09:06:15Z (12:24:56 left), "
        f"store ({_STORE_IDENTITY_LABEL}) expires 09:06:15Z (12:24:56 left); "
        "demands: agent arms 8:00:00 (binding)"
    ) in err, err
    assert err.index("store probe: ok") < err.index("frozen credentials: ok")
    assert len(built) == 1, "the gate is built after the check"
    # `demands`/`binding`: the harness hands every arm's demand over.
    assert meta()["credential_horizon"] == {
        "horizon_s": 28_800,
        "ok": True,
        "demands": {"agent arms": 28_800},
        "binding": "agent arms",
        "sessions": {
            "bedrock": {"identity": _BEDROCK_IDENTITY, "expires_at": _LONG.isoformat()},
            "store": {"identity": _STORE_IDENTITY_LABEL, "expires_at": _LONG.isoformat()},
        },
    }
    _assert_no_horizon_secret(err)
    _assert_no_horizon_secret((runs / "t" / RUN_META_NAME).read_text(encoding="utf-8"))

    # Arm X only: no agent arm to cover, so nothing is checked - even a session that would be
    # short - and run-meta says so.
    asked: list[dict[str, Any]] = []
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            "--no-sandbox",
            arms="x",
            bedrock=_bedrock_session(T2041_EXPIRY),
            asked=asked,
        )
    assert "frozen credentials" not in capsys.readouterr().err
    assert asked == [] and meta()["credential_horizon"] == "not run"

    # `--dry-run` skips it as it skips the canary and the probe: nothing is started or checked.
    code = _horizon_drive(
        tmp_path,
        monkeypatch,
        "--dry-run",
        *cap,
        bedrock=_bedrock_session(T2041_EXPIRY),
        asked=asked,
    )
    assert code == 4
    assert "frozen credentials" not in capsys.readouterr().err
    assert asked == [] and meta()["credential_horizon"] == "not run"


def test_the_horizon_is_the_largest_selected_agent_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The horizon is the cap itself - `--agent-timeout` when given, else the largest
    `default_timeout_s` among the selected agent arms (arm X's own cap never enters it; the same rule
    the timeouts mapping uses) - and the selected arms are handed over. Never a flag of its own: the
    harness promises the arms up to the cap, so the credentials must cover what is promised.
    An **uncontained** arm X (`--no-sandbox` here) adds nothing; a
    contained one demands its execution budget - the tests that follow."""
    asked: list[dict[str, Any]] = []
    with pytest.raises(_Spent):
        _horizon_drive(tmp_path, monkeypatch, "--agent-timeout", "28800", asked=asked)
    assert [call["horizon_s"] for call in asked] == [28_800]
    assert tuple(asked[0]["arms"]) == ("a", "b")

    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(tmp_path, monkeypatch, asked=asked)
    expected = max(default_timeout_s(arm) for arm in ("a", "b"))
    assert [call["horizon_s"] for call in asked] == [expected] == [5_400]

    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(tmp_path, monkeypatch, "--no-sandbox", arms="a+x", asked=asked)
    assert [call["horizon_s"] for call in asked] == [default_timeout_s("a")]
    assert default_timeout_s("x") > default_timeout_s("a"), "arm X's larger cap did not enter"
    assert tuple(asked[0]["arms"]) == ("a", "x")

    assert "horizon" not in build_parser().format_help().lower(), "the cap is the horizon; no flag"


# --- the horizon covers arm X ------------------------------------------------------------------------
#
# A contained arm X's dispatcher refuses its first container when the host session expires
# inside the run's budget, so a horizon judged against the agent-arm cap alone would start an
# arm X that halts at $0. The horizon is the largest *demand* of the selected arms: the agent
# arms' cap, and a contained arm X's execution budget, judged with the product's own predicate.


def test_credential_demands_name_what_each_arm_will_freeze(monkeypatch: pytest.MonkeyPatch) -> None:
    """`credential_demands(arms, timeouts, env, contained_arm_x=)` - `agent arms` is the largest
    selected agent-arm cap; `arm X` is `declared_execution_budget_s(env,
    cap_s=timeouts["x"])` - the `AA_EXECUTION_TIMEOUT` the trial's Settings carry - when arm X is
    selected and will run contained, and absent otherwise (uncontained arm X runs on the host's
    refreshing chain). No agent arm and an uncontained arm X -> nothing to judge."""
    demands = abx_benchmark.credential_demands
    agent_arms, arm_x = arm_credentials.AGENT_ARMS_DEMAND, arm_credentials.ARM_X_DEMAND
    timeouts = {"a": 5_400, "b": 5_400, "x": 9_000}
    monkeypatch.delenv("AA_EXECUTION_TIMEOUT", raising=False)
    env = dict(os.environ)
    assert demands(("a", "b"), timeouts, env, contained_arm_x=False) == {agent_arms: 5_400}
    assert demands(("a", "b", "x"), timeouts, env, contained_arm_x=True) == {
        agent_arms: 5_400,
        arm_x: declared_execution_budget_s(env, cap_s=9_000),
    }
    assert demands(("x",), timeouts, env, contained_arm_x=True) == {arm_x: 8_700}
    assert demands(
        ("x",), timeouts, {**env, "AA_EXECUTION_TIMEOUT": "8687"}, contained_arm_x=True
    ) == {arm_x: 8_687}
    assert demands(("x",), timeouts, env, contained_arm_x=False) == {}
    assert demands(("a", "x"), {**timeouts, "a": 28_800}, env, contained_arm_x=True) == {
        agent_arms: 28_800,
        arm_x: 8_700,
    }
    assert demands(("a", "x"), timeouts, env, contained_arm_x=False) == {agent_arms: 5_400}


def test_a_contained_arm_x_is_refused_when_the_session_is_shorter_than_its_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Arm X alone, contained (the default), `AA_EXECUTION_TIMEOUT=8687`, the
    default session 2:23:29 from expiry - is `EXIT_PREFLIGHT` before any arm starts: the refusal
    names the expiry, the remaining lifetime, the budget with its variable, `T1759_RUN` and the two
    remedies; no run-meta, no value printed. The same session passes for `a+b` (cap 1:30:00);
    `--no-sandbox` and `AA_CONTAINED_ROLES=false` leave arm X out of the demands."""
    runs = tmp_path / "runs"
    monkeypatch.setenv("AA_EXECUTION_TIMEOUT", str(T1759_BUDGET_S))
    monkeypatch.delenv("AA_CONTAINED_ROLES", raising=False)
    asked: list[dict[str, Any]] = []
    code = _horizon_drive(
        tmp_path,
        monkeypatch,
        arms="x",
        bedrock=_bedrock_session(T1759_EXPIRY),
        store=_store_session(_T1759_LONG),
        now=T1759_NOW,
        asked=asked,
    )
    assert code == abx_benchmark.EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "frozen credentials: REFUSED before any container started" in err
    assert "expires at 20:23:33Z, 2:23:29 from now" in err
    assert f"budget of 2:24:47 (AA_EXECUTION_TIMEOUT {T1759_BUDGET_S})" in err
    assert T1759_RUN in err and REFRESH_COMMAND in err
    assert "or lower AA_EXECUTION_TIMEOUT below the remaining lifetime" in err
    assert "--agent-timeout" not in err
    _assert_no_horizon_secret(err)
    assert list(runs.rglob(RUN_META_NAME)) == [], "refused before run-meta"
    assert asked[0]["demands"] == {arm_credentials.ARM_X_DEMAND: T1759_BUDGET_S}
    assert asked[0]["horizon_s"] == T1759_BUDGET_S
    assert asked[0]["contained_arm_x"] is True

    # the agent arms alone, same session: 1:30:00 is covered
    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            arms="a+b",
            bedrock=_bedrock_session(T1759_EXPIRY),
            store=_store_session(_T1759_LONG),
            now=T1759_NOW,
            asked=asked,
        )
    assert asked[0]["demands"] == {arm_credentials.AGENT_ARMS_DEMAND: 5_400}
    assert asked[0]["contained_arm_x"] is False
    out = capsys.readouterr().err
    assert "frozen credentials: ok" in out and "demands: agent arms 1:30:00 (binding)" in out

    # `--no-sandbox`: arm X is uncontained, the agent cap alone binds, the short session passes
    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            "--no-sandbox",
            arms="a+x",
            bedrock=_bedrock_session(T1759_EXPIRY),
            store=_store_session(_T1759_LONG),
            now=T1759_NOW,
            asked=asked,
        )
    assert asked[0]["demands"] == {arm_credentials.AGENT_ARMS_DEMAND: 5_400}

    # `AA_CONTAINED_ROLES=false`, arm X alone: no demand, nothing checked, run-meta says so
    asked.clear()
    capsys.readouterr()
    monkeypatch.setenv("AA_CONTAINED_ROLES", "false")
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            arms="x",
            bedrock=_bedrock_session(T1759_EXPIRY),
            store=_store_session(_T1759_LONG),
            now=T1759_NOW,
            asked=asked,
        )
    assert asked == [] and "frozen credentials" not in capsys.readouterr().err
    meta = json.loads((runs / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["credential_horizon"] == "not run"


def test_run_meta_names_every_demand_and_the_binding_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`a+b+x` contained on long sessions - the ok line ends with every demand, the binding one
    first and marked, and `run-meta.json` -> `credential_horizon` carries `horizon_s` = the binding
    demand, `demands`, `binding` and both session labels (the store session is judged for a
    contained arm X too: its role containers freeze `store_credentials`)."""
    runs = tmp_path / "runs"
    monkeypatch.setenv("AA_EXECUTION_TIMEOUT", str(T1759_BUDGET_S))
    monkeypatch.delenv("AA_CONTAINED_ROLES", raising=False)
    asked: list[dict[str, Any]] = []
    with pytest.raises(_Spent):
        _horizon_drive(tmp_path, monkeypatch, arms="a+b+x", asked=asked)
    err = capsys.readouterr().err
    line = next(ln for ln in err.splitlines() if ln.startswith("frozen credentials: ok"))
    assert line.endswith("; demands: arm X 2:24:47 (binding), agent arms 1:30:00")
    assert asked[0]["contained_arm_x"] is True
    meta = json.loads((runs / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    horizon = meta["credential_horizon"]
    assert horizon["horizon_s"] == T1759_BUDGET_S and horizon["ok"] is True
    assert horizon["demands"] == {"agent arms": 5_400, "arm X": T1759_BUDGET_S}
    assert horizon["binding"] == "arm X"
    assert set(horizon["sessions"]) == {"bedrock", "store"}
    _assert_no_horizon_secret(err)

    # arm X alone, contained: the store session is judged as well (no arm B, one Lorekeeper server per role container)
    asked.clear()
    with pytest.raises(_Spent):
        _horizon_drive(
            tmp_path,
            monkeypatch,
            arms="x",
            bedrock=_bedrock_session(_T1759_LONG),
            store=_store_session(_T1759_LONG),
            now=T1759_NOW,
            asked=asked,
        )
    meta = json.loads((runs / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert set(meta["credential_horizon"]["sessions"]) == {"bedrock", "store"}


#
# --- Bedrock price-list rate cards, and a Bedrock-priced cost on every arm ---------------------------
#
# `install_price_list_rates` runs once per run in `_run_task` - after the credential horizon, before
# `Gate`, dry run included, never failing the run - prints one `bedrock rates:` line per model and
# hands `_write_run_meta` the `pricing` payload; `record_bedrock_cost` puts `bedrock_cost_usd` and
# `pricing_source` on every journal row. The client factory is injected at the command line only
# (`main(price_list_client=...)` from `__main__`), so a programmatic `main()` - every drive in this
# suite - never reaches the network: with no factory the cards come from the cache or the static table.


def test_install_price_list_rates_records_and_prints_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autonomous_agent.harness.accounting import (
        STATIC_TABLE_SOURCE,
        clear_installed_rate_cards,
        rate_card_for,
        rate_source_for,
    )
    from autonomous_agent.harness.arm_run import install_price_list_rates
    from tests.harness.test_bedrock_pricing_api import (
        FABLE,
        FABLE_SERVICENAME,
        FakePricingClient,
        _fable_per_1k,
    )

    secret = _dummy("AKIA", "NOT", "A", "REAL", "KEY", "SENTINEL")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secret)
    clear_installed_rate_cards()
    try:
        fake = FakePricingClient(_fable_per_1k())
        payload = install_price_list_rates(
            [FABLE, FABLE], "us-east-1", client_factory=lambda: fake, cache_dir=tmp_path
        )
        err = capsys.readouterr().err
        assert list(payload) == [FABLE], "one entry per distinct model"
        record = payload[FABLE]
        assert record["source"].startswith("price-list-api")
        assert record["input"] == pytest.approx(11.0) and record["output"] == pytest.approx(55.0)
        assert record["cache_read"] == pytest.approx(0.275)
        assert record["cache_write"] == pytest.approx(13.75)
        assert "fetched_at" in record
        lines = [line for line in err.splitlines() if line.startswith("bedrock rates: ")]
        assert lines == [f"bedrock rates: {FABLE_SERVICENAME} us-east-1 — {record['source']}"]
        assert secret not in err
        assert fake.calls == 1
        # Installed: the pricer reads the fetched card and names its source.
        card = rate_card_for(FABLE)
        assert card is not None and card.input_usd_per_mtok == pytest.approx(11.0)
        assert rate_source_for(FABLE) == record["source"]
    finally:
        clear_installed_rate_cards()

    # No factory - the programmatic path every test drives - is the static table, said so.
    empty = tmp_path / "empty"
    payload = install_price_list_rates([FABLE], "us-east-1", client_factory=None, cache_dir=empty)
    err = capsys.readouterr().err
    assert payload == {FABLE: {"source": STATIC_TABLE_SOURCE}}
    assert f"bedrock rates: {FABLE_SERVICENAME} us-east-1 — {STATIC_TABLE_SOURCE}" in err
    assert rate_source_for(FABLE) == STATIC_TABLE_SOURCE
    assert not empty.exists(), "no client, no fetch, nothing cached"
    # No factory but a cache on disk: the cached card, offline, however old it is.
    payload = install_price_list_rates(
        [FABLE], "us-east-1", client_factory=None, cache_dir=tmp_path
    )
    assert payload[FABLE]["source"].startswith("price-list-api")
    assert "bedrock rates:" in capsys.readouterr().err
    clear_installed_rate_cards()

    # A factory that raises is the same: a warning naming the class, the static table, no traceback.
    def broken() -> object:
        raise RuntimeError(f"boto3 said {secret}")

    payload = install_price_list_rates([FABLE], "us-east-1", client_factory=broken, cache_dir=empty)
    err = capsys.readouterr().err
    assert payload == {FABLE: {"source": STATIC_TABLE_SOURCE}}
    assert "RuntimeError" in err and secret not in err
    clear_installed_rate_cards()


def test_run_task_installs_the_rates_between_the_credential_horizon_and_the_gate(
    tmp_path: Path,
) -> None:
    """Pinned by AST like the other pre-spend calls: `credential_preflight` <
    `install_price_list_rates` < `Gate`, and the single `_write_run_meta` call passes `pricing`."""
    tree = ast.parse(Path(str(abx_benchmark.__file__)).read_text(encoding="utf-8"))
    run_task = next(
        fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "_run_task"
    )
    names = ("credential_preflight", "install_price_list_rates", "Gate", "_write_run_meta")
    calls = {
        node.func.id: node
        for node in ast.walk(run_task)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
    }
    assert set(calls) == set(names)
    assert (
        calls["credential_preflight"].lineno
        < calls["install_price_list_rates"].lineno
        < calls["Gate"].lineno
        < calls["_write_run_meta"].lineno
    )
    assert "pricing" in {kw.arg for kw in calls["_write_run_meta"].keywords}

    # The writer records the payload it is given, and `None` when given none.
    pricing = {"us.anthropic.claude-fable-5-1": {"source": "price-list-api 2026-09-26"}}
    _write_run_meta(
        tmp_path,
        started_at=0.0,
        task=TASK,
        corpus=CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=THREE,
        timeouts={},
        deviations=[],
        pricing=pricing,
    )
    assert json.loads((tmp_path / RUN_META_NAME).read_text(encoding="utf-8"))["pricing"] == pricing
    (tmp_path / "bare").mkdir()
    _write_run_meta(
        tmp_path / "bare",
        started_at=0.0,
        task=TASK,
        corpus=CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=THREE,
        timeouts={},
        deviations=[],
    )
    assert (
        json.loads((tmp_path / "bare" / RUN_META_NAME).read_text(encoding="utf-8"))["pricing"]
        is None
    )

    # `main` carries the factory to `_run_task` on `args`; a programmatic call carries none.
    seen: list[object] = []

    def fake_run_task(args: argparse.Namespace, task: Task, report_path: Path) -> int:
        seen.append(getattr(args, "price_list_client", "absent"))
        return 0

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(abx_benchmark, "_run_task", fake_run_task)
        assert abx_benchmark.main([*LAUNCH, "--report", str(tmp_path / "r.md")]) == 0

        def sentinel() -> object:
            return None

        assert (
            abx_benchmark.main(
                [*LAUNCH, "--report", str(tmp_path / "r.md")], price_list_client=sentinel
            )
            == 0
        )
    assert seen == [None, sentinel]


def test_every_arm_row_carries_a_bedrock_cost_and_its_source() -> None:
    """`record_bedrock_cost` on a, b and x rows: per-model when the row names its models, the
    aggregate otherwise, `None` - never 0.0 - when there is nothing to price; both fields survive
    `as_dict` -> `from_dict`, and a row without them loads with the defaults."""
    from autonomous_agent.harness.abx_harness import record_bedrock_cost
    from autonomous_agent.harness.accounting import (
        STATIC_TABLE_SOURCE,
        ModelUsage,
        modelled_cost_usd,
        per_model_cost_usd,
    )

    fable = "us.anthropic.claude-fable-5-1"

    def usage_of(arm: str) -> Usage:
        usage = Usage(input_tokens=200_000, output_tokens=50_000, cache_read_tokens=3_000_000)
        if arm == "x":
            usage.models_configured = [fable]
        usage.models = [
            ModelUsage(
                model_id=fable,
                provider="bedrock",
                canonical_model="claude-fable-5-1",
                input_tokens=200_000,
                output_tokens=50_000,
                cache_read_tokens=3_000_000,
            )
        ]
        return usage

    for arm in THREE:
        t = Trial(task_id="t", arm=arm, trial=1, status="ok", metrics=Metrics(usage=usage_of(arm)))
        assert t.bedrock_cost_usd is None and t.pricing_source == ""
        record_bedrock_cost(t, model=fable)
        assert t.bedrock_cost_usd == per_model_cost_usd(t.metrics.usage) > 0
        assert t.pricing_source == STATIC_TABLE_SOURCE
        loaded = Trial.from_dict(json.loads(json.dumps(t.as_dict())))
        assert loaded.bedrock_cost_usd == t.bedrock_cost_usd
        assert loaded.pricing_source == STATIC_TABLE_SOURCE

    # No per-model breakdown: the Opus-5 aggregate, and the source says which table did it.
    flat = Trial(
        task_id="t", arm="b", trial=1, status="ok", metrics=Metrics(usage=Usage(input_tokens=1_000))
    )
    record_bedrock_cost(flat, model=fable)
    assert flat.bedrock_cost_usd == modelled_cost_usd(flat.metrics.usage)
    assert flat.pricing_source == STATIC_TABLE_SOURCE

    # Nothing billed: None, never 0.0 - a row that spent nothing has no price.
    empty = Trial(task_id="t", arm="x", trial=1, status="error", metrics=Metrics())
    record_bedrock_cost(empty, model=fable)
    assert empty.bedrock_cost_usd is None
    assert empty.pricing_source == STATIC_TABLE_SOURCE

    # A model with no card anywhere: None, never a figure priced as another model.
    unknown = Trial(
        task_id="t", arm="b", trial=1, status="ok", metrics=Metrics(usage=usage_of("b"))
    )
    unknown.metrics.usage.models[0].model_id = "us.anthropic.claude-nova-9"
    unknown.metrics.usage.models[0].canonical_model = "claude-nova-9"
    record_bedrock_cost(unknown, model="us.anthropic.claude-nova-9")
    assert unknown.bedrock_cost_usd is None

    # A journal row that carries neither key loads with the defaults.
    old = Trial(task_id="t", arm="a", trial=1, status="ok").as_dict()
    del old["bedrock_cost_usd"], old["pricing_source"]
    assert Trial.from_dict(old).bedrock_cost_usd is None
    assert Trial.from_dict(old).pricing_source == ""


# `configured_model_ids` reads model ids only: a value such as `AA_MODEL_RETRY_ATTEMPTS=6` is
# not a model id. The scan keys on `AA_MODEL_ID` and the four `AA_MODEL_<ROLE>` names of
# `ROLE_TIERS`, and keeps a value only when it carries a `.` or a `-`.

T1045_ENV = {
    "AA_MODEL_RETRY_ATTEMPTS": "6",
    "AA_MODEL_MAX_TOKENS": "80000",
    "AA_MODEL_READ_TIMEOUT": "1454",
    "AA_MODEL_RETRY_ATTEMPTS_DEVELOPER": "3",
    "AA_MODEL_TEMPERATURE": "0",
    "AA_MODEL_BUSINESS": "us.anthropic.claude-fable-5-1",
    "AA_MODEL_ARCHITECT_DESIGN": "us.anthropic.claude-fable-5-1",
    "AA_MODEL_DEVELOPER": "us.anthropic.claude-fable-5-1",
    "AA_MODEL_EXECUTER": "us.anthropic.claude-fable-5-1",
}


def test_configured_model_ids_skips_tuning_variables() -> None:
    """Every role at the run's model, the retry count beside them - one id, no `6`."""
    ids = abx_benchmark.configured_model_ids("us.anthropic.claude-fable-5-1", T1045_ENV)
    assert ids == ["us.anthropic.claude-fable-5-1"]
    assert "6" not in ids and "80000" not in ids and "3" not in ids

    tuning_only = {
        k: v
        for k, v in T1045_ENV.items()
        if not k.endswith(("_BUSINESS", "_ARCHITECT_DESIGN", "_DEVELOPER", "_EXECUTER"))
    }
    with_role = abx_benchmark.configured_model_ids(
        "m-1", {**tuning_only, "AA_MODEL_DEVELOPER": "claude-x-1"}
    )
    assert with_role == ["m-1", "claude-x-1"], "the run's model first, then the distinct role id"


def test_configured_model_ids_reads_every_role_key_and_skips_a_bare_number() -> None:
    from autonomous_agent.config import ROLE_TIERS

    assert set(abx_benchmark.MODEL_ID_KEYS) == {"AA_MODEL_ID"} | {
        f"AA_MODEL_{role.upper()}" for role in ROLE_TIERS
    }
    env = {f"AA_MODEL_{role.upper()}": f"model-{role}" for role in ROLE_TIERS}
    env["AA_MODEL_ID"] = "us.model.id"
    ids = abx_benchmark.configured_model_ids(None, env)
    assert set(ids) == {"us.model.id", *(f"model-{role}" for role in ROLE_TIERS)}
    assert len(ids) == len(set(ids)), "distinct"
    # A bare number under a role key is not a model id either.
    assert abx_benchmark.configured_model_ids("m-1", {"AA_MODEL_DEVELOPER": "6"}) == ["m-1"]
    assert abx_benchmark._looks_like_model_id("claude-fable-5-1") is True
    assert abx_benchmark._looks_like_model_id("6") is False
    assert abx_benchmark.configured_model_ids(None, {}) == []


def test_the_pricing_payload_has_no_numeric_only_key(tmp_path: Path) -> None:
    """Run-meta `pricing` is keyed by the ids the scan handed on; offline, the static table names them."""
    from autonomous_agent.harness.accounting import STATIC_TABLE_SOURCE, clear_installed_rate_cards

    clear_installed_rate_cards()
    try:
        ids = abx_benchmark.configured_model_ids("us.anthropic.claude-fable-5-1", T1045_ENV)
        payload = abx_benchmark.install_price_list_rates(
            ids, "us-east-1", client_factory=None, cache_dir=tmp_path
        )
    finally:
        clear_installed_rate_cards()
    assert list(payload) == ["us.anthropic.claude-fable-5-1"]
    assert not any(key.isdigit() for key in payload)
    assert payload["us.anthropic.claude-fable-5-1"] == {"source": STATIC_TABLE_SOURCE}


#
# --- the IMDS preflight - two instruments, and no token is requested anywhere -------------------------
#
# An arm container whose instance metadata service is reachable could obtain the instance role
# - a third, administrative identity beside the two frozen ones
# the harness hands a trial, invisible to `arm_isolation.py`, which audits paths and not network. The
# remedy is the instance's metadata options (IMDSv2 required, hop limit 1);
# these pin the instrument that proves it holds before any arm is paid for. Two instruments, both
# injected here so nothing reaches AWS or a daemon: `DescribeInstances` -> `MetadataOptions` through
# `imds_client_factory`, and one unauthenticated `GET /latest/meta-data/` from a hardened arm
# container through `imds_runner`, whose status line alone is read. **No probe here requests a token,
# and `test_the_imds_probe_requests_no_token` pins that the command never will.**

_IMDS_INSTANCE = "i-06f03240d12fb5613"
_IMDS_REGION = "us-east-1"
_IMDS_PROFILE = "lorekeeper"
_IMDS_PROFILE_LABEL = f"profile {_IMDS_PROFILE!r}"
_HTTP_401 = "IMDS HTTP/1.0 401 Unauthorized\n"
_HTTP_200 = "IMDS HTTP/1.0 200 OK\n"
_TIMEOUT = "IMDS TIMEOUT\n"


def _metadata_options(http_tokens: str, hop_limit: int) -> dict[str, Any]:
    """One `DescribeInstances` page with the instance's `MetadataOptions` - the whole read."""
    return {
        "Reservations": [
            {
                "Instances": [
                    {
                        "InstanceId": _IMDS_INSTANCE,
                        "MetadataOptions": {
                            "State": "applied",
                            "HttpTokens": http_tokens,
                            "HttpPutResponseHopLimit": hop_limit,
                            "HttpEndpoint": "enabled",
                        },
                    }
                ]
            }
        ]
    }


class _FakeClientError(Exception):
    """botocore's `ClientError` shape: `.response["Error"]["Code"]` is what the verdict keeps."""

    def __init__(self, code: str) -> None:
        super().__init__(f"An error occurred ({code}) when calling the DescribeInstances operation")
        self.response = {"Error": {"Code": code, "Message": "not for the record"}}


class _FakeEc2:
    def __init__(self, answer: dict[str, Any] | None = None, error: Exception | None = None):
        self.answer, self.error = answer, error
        self.calls: list[dict[str, Any]] = []

    def describe_instances(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.answer is not None
        return self.answer


def _client_factory(client: _FakeEc2) -> Callable[..., _FakeEc2]:
    asked: list[tuple[str | None, str]] = []

    def factory(profile_name: str | None, region: str) -> _FakeEc2:
        asked.append((profile_name, region))
        return client

    factory.asked = asked  # type: ignore[attr-defined]
    return factory


def _probe_runner(
    stdout: str, returncode: int = 0, stderr: str = ""
) -> Callable[[Sequence[str]], subprocess.CompletedProcess[str]]:
    seen: list[list[str]] = []

    def runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(argv if isinstance(argv, list) else list(argv))
        return processes.completed(list(argv), returncode, stdout=stdout, stderr=stderr)

    runner.seen = seen  # type: ignore[attr-defined]
    return runner


def _imds_closed_verdict() -> Any:
    """An ok verdict for drivers that are not about IMDS (built lazily)."""
    return abx_benchmark.ImdsVerdict(
        options="closed",
        http_tokens="required",
        hop_limit=1,
        profile=_IMDS_PROFILE_LABEL,
        probe="answers",
        probe_status="401",
        ok=True,
        detail="",
        measured=True,
        error="",
        instance_id=_IMDS_INSTANCE,
        region=_IMDS_REGION,
    )


def _imds_drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    client: _FakeEc2 | None = None,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
    allow: str | None = None,
    dmi: str | None = _IMDS_INSTANCE,
    arms: str = "a",
) -> int:
    """`abx_benchmark.main` on `arms` (arm A by default) with `--skip-maven`: every preflight before the IMDS probe stubbed
    the way `_store_drive` stubs them, the instance id and region read from files under `tmp_path`
    (`dmi` `None` writes no asset tag), the store profile on the environment so the host-side read
    names it, the EC2 client and the container runner injected, the credential horizon stubbed ok,
    and `run_arms` raising `_Spent` so no trial can run."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: "docker")
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    clean = CanaryVerdict(ok=True, readable=(), unreadable=("/x",), bwrap="failed: no userns")
    monkeypatch.setattr(abx_benchmark, "canary_preflight", lambda *a, **k: clean)
    horizon = arm_credentials.credential_horizon(
        [("bedrock", "profile default", None)], horizon_s=1, now=_LONG
    )
    monkeypatch.setattr(abx_benchmark, "credential_preflight", lambda *a, **k: horizon)
    store_answering(monkeypatch)  # arm A runs no store probe; faked so none is left real
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AA_ARM_IMAGE", "aa-arm:test")
    monkeypatch.setenv(STORE_PROFILE_ENV, _IMDS_PROFILE)
    monkeypatch.delenv(abx_benchmark.IMDS_PROFILE_ENV, raising=False)
    if allow is None:
        monkeypatch.delenv(abx_benchmark.IMDS_REACHABLE_ENV, raising=False)
    else:
        monkeypatch.setenv(abx_benchmark.IMDS_REACHABLE_ENV, allow)
    tag = tmp_path / "board_asset_tag"
    if dmi is not None:
        tag.write_text(dmi + "\n", encoding="utf-8")
    cloud_init = tmp_path / "instance-data.json"
    cloud_init.write_text(
        json.dumps({"v1": {"region": _IMDS_REGION, "instance_id": _IMDS_INSTANCE}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(abx_benchmark, "DMI_ASSET_TAG", tag)
    monkeypatch.setattr(abx_benchmark, "CLOUD_INIT_INSTANCE_DATA", cloud_init)
    monkeypatch.setattr(
        abx_benchmark,
        "imds_client_factory",
        _client_factory(
            client if client is not None else _FakeEc2(_metadata_options("required", 1))
        ),
    )
    monkeypatch.setattr(
        abx_benchmark, "imds_runner", runner if runner is not None else _probe_runner(_HTTP_401)
    )

    def no_trial(*args: object, **kwargs: object) -> None:
        raise AssertionError("a trial ran")

    def spent(*args: object, **kwargs: object) -> None:
        raise _Spent

    monkeypatch.setattr(abx_benchmark, "run_trial", no_trial)
    monkeypatch.setattr(abx_benchmark, "run_arms", spent)
    return abx_benchmark.main(
        [
            *LAUNCH,
            "--arm",
            arms,
            "--layout",
            "mono",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
            *extra,
        ]
    )


def test_the_imds_preflight_refuses_an_instance_whose_metadata_options_are_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`optional` / hop limit 2 is an open instance: the role is one token away
    from every arm. Refused before the store probe, before the gate and before run-meta; the refusal
    names the remedy with the instance id, the profile and the region, and the override."""
    client = _FakeEc2(_metadata_options("optional", 2))
    code = _imds_drive(tmp_path, monkeypatch, client=client, runner=_probe_runner(_HTTP_200))
    assert code == abx_benchmark.EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "imds: OPEN at the instance (IMDSv2 optional, hop limit 2)" in err
    assert "container probe: answers-v1 (200)" in err
    assert "the instance role is exposed to every arm" in err
    assert "REFUSED" in err
    remedy = abx_benchmark.IMDS_REMEDY.format(instance_id=_IMDS_INSTANCE)
    assert remedy in err, "the remedy names the instance"
    assert f"--profile {_IMDS_PROFILE}" in err and f"--region {_IMDS_REGION}" in err
    assert f"{abx_benchmark.IMDS_REACHABLE_ENV}={abx_benchmark.IMDS_ALLOW_VALUE}" in err
    assert not (tmp_path / "runs" / "t" / RUN_META_NAME).exists(), "refused before run-meta"
    assert client.calls == [{"InstanceIds": [_IMDS_INSTANCE]}], "one read, the instance named"


def test_the_imds_preflight_passes_closed_options_and_records_the_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`required` / hop limit 1 is a closed instance: the launch proceeds, the line says
    what both instruments read, and run-meta `imds` carries the nine keys. With IMDSv1 answering
    `200` from the container the instance still says closed, so the run still proceeds - the probe is
    recorded for the operator to read, not judged over the instance's own word."""
    asked = _probe_runner(_HTTP_401)
    with pytest.raises(_Spent):
        _imds_drive(tmp_path, monkeypatch, runner=asked)
    err = capsys.readouterr().err
    assert (
        "imds: closed at the instance (IMDSv2 required, hop limit 1) · container probe: answers (401)"
        in err
    )
    assert "REFUSED" not in err
    assert len(asked.seen) == 1, "one container start"  # type: ignore[attr-defined]
    meta = json.loads((tmp_path / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    imds = meta["imds"]
    assert set(imds) == {
        "options",
        "http_tokens",
        "hop_limit",
        "profile",
        "probe",
        "probe_status",
        "ok",
        "allowed",
        "detail",
    }
    assert imds["options"] == "closed" and imds["http_tokens"] == "required"
    assert imds["hop_limit"] == 1 and imds["profile"] == _IMDS_PROFILE_LABEL
    assert imds["probe"] == "answers" and imds["probe_status"] == "401"
    assert imds["ok"] is True and imds["allowed"] is False
    assert abx_benchmark.IMDS_ALLOWED_DEVIATION not in meta["deviations"]

    with pytest.raises(_Spent):
        _imds_drive(tmp_path / "v1", monkeypatch, runner=_probe_runner(_HTTP_200))
    meta = json.loads((tmp_path / "v1" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["imds"]["probe"] == "answers-v1" and meta["imds"]["probe_status"] == "200"
    assert meta["imds"]["ok"] is True


def test_unknown_options_pass_only_when_the_container_cannot_reach_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The profile's account is not the instance's (`InvalidInstanceID.NotFound`), so the host read
    is `unknown`: a `401` from the container proves only that IMDSv1 is off, never the hop limit, so
    that is refused; a silent service is the one answer that needs no host read; a probe that did not
    run is nothing measured and refused too. The error code is kept, no value is printed."""
    unknown = _FakeEc2(error=_FakeClientError("InvalidInstanceID.NotFound"))
    code = _imds_drive(tmp_path / "a", monkeypatch, client=unknown, runner=_probe_runner(_HTTP_401))
    assert code == abx_benchmark.EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert (
        f"imds: metadata options unknown (InvalidInstanceID.NotFound via {_IMDS_PROFILE_LABEL})"
        in err
    )
    assert "the hop limit cannot be confirmed from here" in err
    assert "not for the record" not in err, "the message body is not repeated"

    with pytest.raises(_Spent):
        _imds_drive(tmp_path / "b", monkeypatch, client=unknown, runner=_probe_runner(_TIMEOUT))
    err = capsys.readouterr().err
    assert "container probe: silent (timeout)" in err and "REFUSED" not in err
    meta = json.loads((tmp_path / "b" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["imds"]["options"] == "unknown" and meta["imds"]["probe"] == "silent"
    assert meta["imds"]["hop_limit"] is None and meta["imds"]["http_tokens"] is None

    dead = _probe_runner("", returncode=125, stderr="docker: Error response from daemon: no image")
    code = _imds_drive(tmp_path / "c", monkeypatch, client=unknown, runner=dead)
    assert code == abx_benchmark.EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "container probe: unmeasured" in err and "docker run exited 125" in err

    # No asset tag to read (not an EC2 instance, or the file is absent): the host read is unknown
    # with that reason, no client is built, and the verdict falls to the probe alone.
    with pytest.raises(_Spent):
        _imds_drive(
            tmp_path / "d", monkeypatch, client=unknown, runner=_probe_runner(_TIMEOUT), dmi=None
        )
    err = capsys.readouterr().err
    assert "metadata options unknown (no instance id" in err
    assert unknown.calls == [{"InstanceIds": [_IMDS_INSTANCE]}] * 3, "no read without an id"


def test_the_imds_override_and_the_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`AA_IMDS_REACHABLE=allow` lets an open instance through, says so on the line, records
    `allowed` and puts the deviation on every arm; a dry run starts no container and records
    `not run`."""
    client = _FakeEc2(_metadata_options("optional", 2))
    with pytest.raises(_Spent):
        _imds_drive(tmp_path / "allow", monkeypatch, client=client, allow="allow")
    err = capsys.readouterr().err
    assert "imds: OPEN at the instance" in err
    assert f"allowed by {abx_benchmark.IMDS_REACHABLE_ENV}={abx_benchmark.IMDS_ALLOW_VALUE}" in err
    assert "REFUSED" not in err
    meta = json.loads(
        (tmp_path / "allow" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["imds"]["ok"] is False and meta["imds"]["allowed"] is True
    assert abx_benchmark.IMDS_ALLOWED_DEVIATION in meta["deviations"]

    # Any other value of the variable is not the override.
    code = _imds_drive(tmp_path / "no", monkeypatch, client=client, allow="yes")
    assert code == abx_benchmark.EXIT_PREFLIGHT

    never = _probe_runner("")
    dry_client = _FakeEc2(error=AssertionError("the host read ran on a dry run"))
    _imds_drive(tmp_path / "dry", monkeypatch, "--dry-run", client=dry_client, runner=never)
    assert never.seen == [], "a dry run starts no container"  # type: ignore[attr-defined]
    assert dry_client.calls == [], "a dry run reads nothing"
    meta = json.loads((tmp_path / "dry" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["imds"] == abx_benchmark.IMDS_NOT_RUN


def test_the_imds_probe_requests_no_token() -> None:
    """The container asks the service
    nothing a credential-stealing program would ask for. One unauthenticated `GET`, the status line
    read and nothing more; no `PUT`, no token path, no token header - pinned as absences."""
    command = abx_benchmark.imds_probe_command()
    assert "PUT" not in command
    assert "api/token" not in command
    assert "X-aws-ec2-metadata-token" not in command
    assert command.count("GET /latest/meta-data/ HTTP/1.0") == 1
    assert "169.254.169.254" in command and "/dev/tcp/" in command
    assert f"timeout {abx_benchmark.IMDS_PROBE_TIMEOUT_S}" in command
    assert "read -r" in command, "the status line is read, nothing after it"
    for tool in ("curl", "wget", "python"):
        assert tool not in command, tool

    # The parser reads the tagged line and nothing else.
    parse = abx_benchmark.parse_imds_probe
    assert parse(_HTTP_401, 0, "")[:2] == ("answers", "401")
    assert parse("IMDS HTTP/1.1 403 Forbidden\n", 0, "")[:2] == ("answers", "403")
    assert parse(_HTTP_200, 0, "")[:2] == ("answers-v1", "200")
    assert parse(_TIMEOUT, 0, "")[:2] == ("silent", "timeout")
    assert parse("IMDS REFUSED\n", 0, "")[:2] == ("silent", "connection refused")
    probe, _status, error = parse("", 125, "docker: Error response from daemon")
    assert probe == "unmeasured" and "exited 125" in error
    probe, _status, error = parse("nothing tagged\n", 0, "")
    assert probe == "unmeasured" and "no tagged line" in error


def test_the_imds_metadata_options_read_names_the_profile_it_tried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`AA_INSTANCE_PROFILE` first, else `LOREKEEPER_AWS_PROFILE`, else the default session; the
    verdict records the name tried and never a value; `open` keeps both values it read."""
    client = _FakeEc2(_metadata_options("optional", 2))
    factory = _client_factory(client)
    options = abx_benchmark.instance_metadata_options(
        instance_id=_IMDS_INSTANCE,
        region=_IMDS_REGION,
        profile="ops",
        client_factory=factory,
    )
    assert options.state == "open"
    assert (options.http_tokens, options.hop_limit) == ("optional", 2)
    assert options.profile == "profile 'ops'"
    assert factory.asked == [("ops", _IMDS_REGION)]  # type: ignore[attr-defined]

    closed = abx_benchmark.instance_metadata_options(
        instance_id=_IMDS_INSTANCE,
        region=_IMDS_REGION,
        profile=None,
        client_factory=_client_factory(_FakeEc2(_metadata_options("required", 1))),
    )
    assert closed.state == "closed" and closed.profile == "profile default"

    denied = abx_benchmark.instance_metadata_options(
        instance_id=_IMDS_INSTANCE,
        region=_IMDS_REGION,
        profile=None,
        client_factory=_client_factory(_FakeEc2(error=_FakeClientError("AccessDenied"))),
    )
    assert denied.state == "unknown" and denied.error == "AccessDenied"

    # Which profile the preflight picks, from the environment.
    env = {abx_benchmark.IMDS_PROFILE_ENV: "ops", STORE_PROFILE_ENV: _IMDS_PROFILE}
    assert abx_benchmark.imds_profile(env) == "ops"
    assert abx_benchmark.imds_profile({STORE_PROFILE_ENV: _IMDS_PROFILE}) == _IMDS_PROFILE
    assert abx_benchmark.imds_profile({}) is None

    # The two host readings, from files, never from the network.
    tag = tmp_path / "tag"
    tag.write_text("i-0abc123def4567890\n", encoding="utf-8")
    assert abx_benchmark.instance_id_from_dmi(tag) == "i-0abc123def4567890"
    tag.write_text("not an instance\n", encoding="utf-8")
    assert abx_benchmark.instance_id_from_dmi(tag) is None
    assert abx_benchmark.instance_id_from_dmi(tmp_path / "absent") is None
    data = tmp_path / "instance-data.json"
    data.write_text(json.dumps({"v1": {"region": "eu-west-1"}}), encoding="utf-8")
    assert abx_benchmark.region_from_cloud_init(data, {}) == "eu-west-1"
    assert abx_benchmark.region_from_cloud_init(
        tmp_path / "absent", {"AWS_REGION": "us-east-2"}
    ) == ("us-east-2")
    assert abx_benchmark.region_from_cloud_init(tmp_path / "absent", {}) is None


# --- Cache baseline recorded --------------------------------------------------------------------------


def _snapshot(tmp_path: Path) -> Path:
    """A small snapshot in the operator's shape, under `tmp_path`; the real one is never read."""
    base = tmp_path / "snapshot"
    (base / "m2" / "repository" / "org" / "x").mkdir(parents=True)
    (base / "m2" / "repository" / "org" / "x" / "x-1.0.jar").write_bytes(b"jar")
    (base / "npm").mkdir()
    (base / "go").mkdir()
    return base


def test_run_meta_records_the_cache_baseline_or_unset(tmp_path: Path) -> None:
    """`arm_cache_baseline` is the snapshot's record when one was seeded and the string `unset`
    otherwise - the run's own statement of which snapshot its arms ran on."""
    from autonomous_agent.harness.arm_cache import describe_baseline

    record = describe_baseline(_snapshot(tmp_path))
    assert record is not None
    run = tmp_path / "run"
    run.mkdir()

    def write(**extra: Any) -> dict[str, Any]:
        _write_run_meta(
            run,
            started_at=0.0,
            task=TASK,
            corpus=CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=THREE,
            timeouts={},
            deviations=[],
            **extra,
        )
        loaded: dict[str, Any] = json.loads((run / RUN_META_NAME).read_text(encoding="utf-8"))
        return loaded

    seeded = write(arm_cache_baseline=record.as_dict())
    assert seeded["arm_cache_baseline"]["digest"] == record.digest
    assert seeded["arm_cache_baseline"]["kinds"]["m2"]["files"] == 1
    assert seeded["arm_cache_baseline"]["maven_offline"] is True
    assert write()["arm_cache_baseline"] == "unset"
    assert write(arm_cache_baseline=None)["arm_cache_baseline"] == "unset"


def test_the_contained_arms_deviation_carries_the_snapshot_clause(tmp_path: Path) -> None:
    """The deviation list carries the contained-arms sentence rendered with the Maven clause the run
    read - not the template constant - both when a snapshot was seeded and when none was."""
    from autonomous_agent.harness.abx_harness import (
        CONTAINED_ARMS_DEVIATION,
        contained_arms_deviation,
    )
    from autonomous_agent.harness.arm_cache import describe_baseline

    kwargs: dict[str, Any] = {
        "arms": ["a", "b", "x"],
        "scheduling": "concurrent",
        "layout": "mono",
        "no_sandbox": False,
        "skip_maven": False,
        "dry_run": False,
    }
    unset = _deviations_for(**kwargs)
    assert contained_arms_deviation(None) in unset
    assert CONTAINED_ARMS_DEVIATION not in unset, "the template is not what a run records"
    assert any("Maven ran online: no snapshot was seeded" in d for d in unset)

    record = describe_baseline(_snapshot(tmp_path))
    assert record is not None
    seeded = _deviations_for(cache_baseline=record, **kwargs)
    assert contained_arms_deviation(record) in seeded
    assert any(f"Maven ran offline from snapshot {record.short}" in d for d in seeded)
    assert len(seeded) == len(unset), "one sentence, rendered two ways"


def test_a_seeded_snapshot_reaches_run_meta_through_run_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`_run_task` describes the snapshot `AA_ARM_CACHE_BASELINE` names once, before any trial, prints
    a `cache baseline:` line, and the record rides the single pre-spend run-meta write; unset reads
    `unset` on both; a named directory that is absent refuses before spend."""
    from autonomous_agent.harness.arm_cache import describe_baseline

    runs = tmp_path / "runs"

    def meta() -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads(
            (runs / "t" / RUN_META_NAME).read_text(encoding="utf-8")
        )
        return loaded

    base = _snapshot(tmp_path)
    record = describe_baseline(base)
    assert record is not None
    monkeypatch.setenv("AA_ARM_CACHE_BASELINE", str(base))
    with pytest.raises(_Spent):
        _store_drive(tmp_path, monkeypatch, "--no-sandbox", arms="a+x")
    err = capsys.readouterr().err
    assert f"cache baseline: snapshot {record.short}" in err, err
    assert meta()["arm_cache_baseline"]["digest"] == record.digest
    assert any(f"snapshot {record.short}" in d for d in meta()["deviations"])

    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    with pytest.raises(_Spent):
        _store_drive(tmp_path, monkeypatch, "--no-sandbox", arms="a+x")
    err = capsys.readouterr().err
    assert "cache baseline: unset" in err, err
    assert meta()["arm_cache_baseline"] == "unset"
    assert any("Maven ran online: no snapshot was seeded" in d for d in meta()["deviations"])

    monkeypatch.setenv("AA_ARM_CACHE_BASELINE", str(tmp_path / "absent"))
    (runs / "t" / RUN_META_NAME).unlink()
    assert (
        _store_drive(tmp_path, monkeypatch, "--no-sandbox", arms="a+x")
        == abx_benchmark.EXIT_PREFLIGHT
    )
    assert "AA_ARM_CACHE_BASELINE" in capsys.readouterr().err
    assert not (runs / "t" / RUN_META_NAME).exists(), "refused before run-meta"


# --- Bubblewrap declined --------------------------------------------------------------------------


def test_the_inner_sandbox_decision_reads_declined_not_applicable_or_not_measured() -> None:
    """The canary's measured `inner_sandbox` note maps to the recorded decision:
    an `unavailable:` reading is *declined* (the daemon-side seccomp allowance that would
    let bubblewrap start is not granted), `ok` needs no decision, and a dry
    run's `unmeasured` made no measurement to decide on."""
    from autonomous_agent.harness.arm_run import (
        INNER_SANDBOX_DECLINED,
        INNER_SANDBOX_DECLINED_DATE,
        INNER_SANDBOX_NOT_APPLICABLE,
        INNER_SANDBOX_NOT_MEASURED,
        inner_sandbox_decision,
    )

    assert INNER_SANDBOX_DECLINED_DATE == "26/09/2026"
    assert INNER_SANDBOX_DECLINED == "declined 26/09/2026 - see .sdd/DESIGN.md Decisions"
    reason = "unavailable: bwrap: No permissions to creating new namespace"
    assert inner_sandbox_decision(reason) == INNER_SANDBOX_DECLINED
    assert inner_sandbox_decision("unavailable: not measured") == INNER_SANDBOX_DECLINED
    assert inner_sandbox_decision("ok") == INNER_SANDBOX_NOT_APPLICABLE == "not applicable"
    assert inner_sandbox_decision("unmeasured") == INNER_SANDBOX_NOT_MEASURED == "not measured"


def test_the_inner_sandbox_line_carries_the_decision_only_when_unavailable() -> None:
    """The launch line printed right after the canary's own: the decision rides only the reading it
    applies to."""
    from autonomous_agent.harness.arm_run import inner_sandbox_line

    line = inner_sandbox_line("unavailable: bwrap: No permissions to creating new namespace")
    assert line == "inner sandbox: unavailable (declined 26/09/2026)"
    assert inner_sandbox_line("ok") == "inner sandbox: ok"
    assert inner_sandbox_line("unmeasured") == "inner sandbox: unmeasured"


def test_the_declined_deviation_is_appended_only_when_the_canary_read_unavailable() -> None:
    """`_deviations_for(inner_sandbox_declined=True)` appends one sentence carrying the same words
    as the launch line, after the contained-arms sentence and before the scheduling one (which
    stays last); without the flag the list is unchanged."""
    from autonomous_agent.harness.abx_harness import contained_arms_deviation
    from autonomous_agent.harness.arm_run import INNER_SANDBOX_DECLINED_DEVIATION

    kwargs: dict[str, object] = {
        "arms": ["a", "b", "x"],
        "scheduling": "concurrent",
        "layout": "mono",
        "no_sandbox": False,
        "skip_maven": False,
        "dry_run": False,
    }
    without = _deviations_for(**kwargs)  # type: ignore[arg-type]
    assert INNER_SANDBOX_DECLINED_DEVIATION not in without
    with_it = _deviations_for(inner_sandbox_declined=True, **kwargs)  # type: ignore[arg-type]
    assert INNER_SANDBOX_DECLINED_DEVIATION in with_it
    assert len(with_it) == len(without) + 1
    assert "declined 26/09/2026" in INNER_SANDBOX_DECLINED_DEVIATION
    assert "inner sandbox" in INNER_SANDBOX_DECLINED_DEVIATION
    assert with_it.index(INNER_SANDBOX_DECLINED_DEVIATION) > with_it.index(
        contained_arms_deviation(None)
    )
    assert with_it[-1] == without[-1], "the scheduling sentence stays last"


# --- arm X priced over the ledger harvest ------------------------------------------------------------


def _research_trace(run_dir: Path, name: str, jobs: Sequence[Mapping[str, Any]]) -> None:
    """A `trace.jsonl` at `run_dir/aa-runs/<name>/` holding one `research`/`job` event per entry of
    `jobs` (plus the dispatch events a real run writes around them), the way a moved run reads."""
    trace = run_dir / "aa-runs" / name / "trace.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    events: list[Mapping[str, Any]] = [{"node": "tool", "phase": "attempt", "tool": "search_code"}]
    for role in dict.fromkeys(str(j.get("role", "architect_design")) for j in jobs):
        events.append({"node": "research", "phase": "dispatch", "role": role, "jobs": 1})
    events += [{"node": "research", "phase": "job", "status": "done", **j} for j in jobs]
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))


def test_the_cost_table_and_the_h10_finding_name_the_harvest_basis(tmp_path: Path) -> None:
    """The cost cell renders the row's own `bedrock_cost_usd` with its
    rate source and basis; the executive summary's `billed tokens` row counts what the row was priced
    over; the finding on a harvest-priced row whose harvest outranks its graph names the researcher
    Agents and quotes both figures, beside the `agreed` and plain `DISAGREED` wordings.
    """
    from autonomous_agent.harness.abx_harness import PRICING_BASIS_HARVEST, record_bedrock_cost
    from autonomous_agent.harness.accounting import STATIC_TABLE_SOURCE
    from autonomous_agent.harness.arm_run import _bedrock_cost
    from tests.harness.test_abx_harness import _T1045_GRAPH, _T1045_HARVEST, _arm_x_row

    fable = "us.anthropic.claude-fable-5-1"
    name = "multi-company-v1-x-1"

    def arm_x(harvest: Mapping[str, int] | None, run_dir: Path) -> Trial:
        row = _arm_x_row(harvest=harvest)
        # The recorded path is the box's and the day's; the report reads the run by its own name.
        row.artifacts["aa_run_dir"] = f"/nonexistent/{name}"
        record_bedrock_cost(row, model=fable)
        return row

    # (1) Priced over the harvest: the cell is the row's own figure, named with its list and basis.
    _research_trace(
        tmp_path,
        name,
        [
            {"role": "business", "job": 1, "model_calls": 30, "output_tokens": 50_000},
            {"role": "business", "job": 2, "model_calls": 39, "output_tokens": 53_556},
            {"job": 1, "model_calls": 74, "output_tokens": 171_341},
        ],
    )
    x = arm_x(_T1045_HARVEST, tmp_path)
    assert x.pricing_basis == PRICING_BASIS_HARVEST
    usd, how = _bedrock_cost(x)
    assert usd == x.bedrock_cost_usd
    assert how == f"per-model; {STATIC_TABLE_SOURCE}; over the ledger harvest"

    body = _report(tmp_path, b=_trial(arm="b"), x=x)
    assert (
        f"${x.bedrock_cost_usd:.4f} (per-model; {STATIC_TABLE_SOURCE}; over the ledger harvest)"
        in body
    )
    assert (
        "**167,847,013**" in body
    ), "the executive summary counts the harvest the row was priced over"
    assert "**162,974,939**" not in body
    finding = next(line for line in body.splitlines() if "H10's per-role usage harvest" in line)
    assert "**outranked** the `GraphResult`" in finding
    assert "$168.45 over the graph, $195.16 over the harvest" in body
    assert "researcher Agents" in body and "not a defect" in body
    assert "Business Agent: 2 jobs, 69 model calls, 103,556 output tokens" in body
    assert "Solutions-Architect: 1 job, 74 model calls, 171,341 output tokens" in body

    # (2) The same row on a run whose trace shows no research: the researcher Agents explain nothing.
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    _research_trace(quiet, name, [])
    body = abx_benchmark.render_report(
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        trials={"b": [_trial(arm="b")], "x": [arm_x(_T1045_HARVEST, quiet)]},
        gate=Gate(enabled=False),
        model="us.anthropic.claude-opus-5",
        layout="multirepo",
        run_id="smoke",
        run_dir=quiet,
        artifacts_dir=quiet / "artifacts",
        timeouts={"b": 1800, "x": 3900},
        deviations=[],
        started_at=0.0,
        arms=("b", "x"),
    )
    assert "dispatched no research" in body and "not a defect" not in body

    # (3) Agreement and a plain disagreement (graph above harvest).
    agreeing = arm_x(_T1045_GRAPH, tmp_path)
    assert agreeing.pricing_basis == "graph_result", "a tie stays on the graph"
    agreed = _report(tmp_path / "agreed", b=_trial(arm="b"), x=agreeing)
    line = next(s for s in agreed.splitlines() if "H10's per-role usage harvest" in s)
    assert "agreed with the `GraphResult`" in line and "outranked" not in agreed
    under = {k: v - 1 for k, v in _T1045_GRAPH.items()}
    graph_row = arm_x(under, tmp_path)
    assert graph_row.pricing_basis == "graph_result"
    assert _bedrock_cost(graph_row)[1] == f"per-model; {STATIC_TABLE_SOURCE}; over the graph"
    disagreed = _report(tmp_path / "under", b=_trial(arm="b"), x=graph_row)
    line = next(s for s in disagreed.splitlines() if "H10's per-role usage harvest" in s)
    assert "**DISAGREED** with the `GraphResult`" in line and "outranked" not in disagreed
    assert "**162,974,939**" in disagreed, "a graph-priced row counts the graph"

    # (4) A row without the fields: the metrics are priced from the tokens, and no basis is named.
    older = _trial(arm="x", usage=Usage(input_tokens=1_000))
    assert older.bedrock_cost_usd is None and older.pricing_basis == ""
    assert "over the" not in _bedrock_cost(older)[1]


# --- the per-role table and the repairs cell -----------------------------------------------------------


def test_the_per_role_table_sums_the_developer_family_and_reads_either_repairs_key(
    tmp_path: Path,
) -> None:
    """Arm X's per-role table shows the three Developer keys and a `developer (all)` sum under them; the
    repairs cell renders a record spelled `integration_report` and one spelled `executer_report` alike.
    """
    from autonomous_agent.harness.accounting import Usage
    from autonomous_agent.harness.arm_run import _baseline_repairs_cell

    by_role = {
        "business": {
            "input_tokens": 10,
            "output_tokens": 1,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        },
        "developer": {
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_read_tokens": 1000,
            "cache_creation_tokens": 20,
        },
        "developer[integration]": {
            "input_tokens": 200,
            "output_tokens": 20,
            "cache_read_tokens": 2000,
            "cache_creation_tokens": 40,
        },
        "developer[test_preflight]": {
            "input_tokens": 50,
            "output_tokens": 5,
            "cache_read_tokens": 500,
            "cache_creation_tokens": 10,
        },
    }
    x = _trial(usage=Usage(input_tokens=360, output_tokens=36, by_role=by_role))
    text = _report(tmp_path, x=x)
    table = text.split("**Arm X, per role**", 1)[1].split("Per-role sums", 1)[0]
    assert "| developer | 100 | 10 | 1,000 | 20 |" in table
    assert "| developer[integration] | 200 | 20 | 2,000 | 40 |" in table
    assert "| developer[test_preflight] | 50 | 5 | 500 | 10 |" in table
    assert "| **developer (all)** | 350 | 35 | 3,500 | 70 |" in table
    assert table.index("| developer[test_preflight] |") < table.index("| **developer (all)** |")
    # One Developer key alone needs no sum row.
    single = _report(
        tmp_path, x=_trial(usage=Usage(input_tokens=1, by_role={"developer": by_role["developer"]}))
    )
    assert "developer (all)" not in single
    new = _trial()
    new.baseline_repairs = {
        "related": ["a"],
        "unrelated": [],
        "incidental": ["b"],
        "integration_report": "present",
    }
    old = _trial()
    old.baseline_repairs = {
        "related": ["a"],
        "unrelated": [],
        "incidental": ["b"],
        "executer_report": "present",
    }
    assert _baseline_repairs_cell(new) == _baseline_repairs_cell(old) == "1 / 0 / 1"


def test_run_meta_and_log_record_observability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The harness resolves the detail once, prints one `observability:`
    line beside the other preflight lines and records the same under `observability` in
    `run-meta.json`; an orchestrator process that already owns the sinks keeps them."""
    from autonomous_agent import observability as obs
    from autonomous_agent.harness.abx_harness import LorekeeperHealth

    for key in (
        "AA_OBSERVABILITY_DETAIL",
        "AGENT_OBSERVABILITY_ENABLED",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(obs, "_INSTALLED", None)
    obs.uninstall_sinks()
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True)
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: None)
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
    argv = [
        *LAUNCH,
        "--arm",
        "a",
        "--dry-run",
        "--skip-maven",
        "--report",
        str(tmp_path / "r.md"),
    ]

    try:
        assert abx_benchmark.main([*argv, "--run-id", "one"]) == 4
        err = capsys.readouterr().err
        assert "observability: detail=detailed enabled=False exporter=none\n" in err
        meta = json.loads((tmp_path / "runs" / "one" / RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["observability"] == {"detail": "detailed", "enabled": False, "exporter": "none"}
        assert obs.installed_sinks() is None, "nothing enabled: the harness installs nothing"
        # Enabled, another word: the sinks are the harness's, the line and the record say so.
        monkeypatch.setenv("AA_OBSERVABILITY_DETAIL", "summary")
        monkeypatch.setenv("AGENT_OBSERVABILITY_ENABLED", "true")
        assert abx_benchmark.main([*argv, "--run-id", "two"]) == 4
        err = capsys.readouterr().err
        assert "observability: detail=summary enabled=True exporter=none\n" in err
        meta = json.loads((tmp_path / "runs" / "two" / RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["observability"] == {"detail": "summary", "enabled": True, "exporter": "none"}
        installed = obs.installed_sinks()
        assert installed is not None and installed.detail == "summary"
        assert (
            installed.attributes["aa.role"] == "harness"
            and installed.attributes["aa.kind"] == "run"
        )
        assert (
            installed.attributes["aa.run_id"] == "two"
            and installed.attributes["aa.task"] == TASK.id
        )
        # A process that already owns the sinks (the AgentCore orchestrator) keeps them as they are.
        obs.uninstall_sinks()
        owner = obs.install_sinks(
            {"AGENT_OBSERVABILITY_ENABLED": "true"},
            detail="detailed",
            attributes={"aa.role": "orchestrator", "aa.kind": "flow"},
        )
        assert abx_benchmark.main([*argv, "--run-id", "three"]) == 4
        assert obs.installed_sinks() is owner and owner is not None
        assert owner.attributes == {"aa.role": "orchestrator", "aa.kind": "flow"}
        assert (
            "observability: detail=summary enabled=True exporter=none\n" in capsys.readouterr().err
        )
        # A bad word is a preflight refusal, before anything is written.
        monkeypatch.setenv("AA_OBSERVABILITY_DETAIL", "verbose")
        assert abx_benchmark.main([*argv, "--run-id", "four"]) == abx_benchmark.EXIT_PREFLIGHT
        assert "AA_OBSERVABILITY_DETAIL" in capsys.readouterr().err
        assert not (tmp_path / "runs" / "four" / RUN_META_NAME).exists()
    finally:
        obs.uninstall_sinks()
    # The writer alone: no record given is `None`.
    _write_run_meta(
        tmp_path,
        started_at=0.0,
        task=TASK,
        corpus=CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=THREE,
        timeouts={},
        deviations=[],
    )
    assert (
        json.loads((tmp_path / RUN_META_NAME).read_text(encoding="utf-8"))["observability"] is None
    )


# =====================================================================================================
# The re-render over a recorded run directory (legacy journal, baseline counts, recorded
# deviations, the orchestration record), the inert trial-budget warning, three tests of
# `abx_harness`.
# =====================================================================================================

ROOT = Path(__file__).resolve().parents[2]


def _recorded_run(
    tmp_path: Path, rows: Sequence[Mapping[str, Any]], **meta: Any
) -> tuple[Path, Path]:
    """A run directory a re-render accepts: the journal rows given and a `run-meta.json` carrying the
    keys `_rerender` refuses to guess (task, corpus, start) plus whatever `meta` adds or overrides; a key
    set to `None` is omitted, which is how a meta without that key is spelled."""
    run_dir = tmp_path / "recorded-run"
    run_dir.mkdir()
    (run_dir / JOURNAL_NAME).write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    record: dict[str, Any] = {
        "task": TASK.id,
        "corpus": CORPUS.name,
        "started_at": 1_790_000_000.0,
        "arm_naming": ARM_NAMING,
        "model": "m",
        "layout": "mono",
        "gate_enabled": False,
        **meta,
    }
    (run_dir / RUN_META_NAME).write_text(
        json.dumps({k: v for k, v in record.items() if v is not None}), encoding="utf-8"
    )
    return run_dir, tmp_path / "report.md"


def _journal_row(arm: str, **extra: Any) -> dict[str, Any]:
    return {"task_id": TASK.id, "arm": arm, "trial": 1, "status": "ok", **extra}


def test_a_rerender_over_a_legacy_journal_translates_the_arms_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run recorded under the former arm ids re-renders with every arm visible and the translation
    disclosed.

    The rows carry no `arm_naming` key and the former ids (`0`/`a`/`b`), and so does the run's
    meta. `Trial.from_dict` must
    translate the rows (0->a, a->b, b->x) and `_rerender` the meta's `arms` and `timeouts` the same way,
    so no arm vanishes from the report and no cap addresses the wrong arm; and the report must carry
    the disclosure, because the run directory's own artifact names keep the former letters.
    """
    rows = [
        {
            "task_id": TASK.id,
            "arm": old_arm,  # the former ids, deliberately without "arm_naming"
            "trial": 1,
            "status": "ok",
            "metrics": {
                "wall_clock_s": 100.0,
                "usage": {"input_tokens": 1_000_000, "output_tokens": 20_000},
            },
        }
        for old_arm in ("0", "a", "b")
    ]
    run_dir, report_path = _recorded_run(
        tmp_path,
        rows,
        arm_naming=None,
        arms=["0", "a", "b"],
        timeouts={"0": 1800, "a": 1800, "b": 3900},
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    body = report_path.read_text(encoding="utf-8")
    # every arm survives the load, under the current letters
    for label in ("arm A", "arm B", "arm X"):
        assert label in body, f"{label} vanished from the legacy re-render"
    # and the translation is disclosed rather than silent, where deviations live
    assert "predates the 2026-08-28 arm renaming" in _row(body, "deviations")
    # the caps were translated with the arms: arm X's is the former `b` cap, not a zero
    assert "arm X 3900s" in _row(body, "per-trial cap")
    capsys.readouterr()  # keep the printed path off the test output


def test_a_rerender_renders_recorded_baseline_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Arm X: the baseline's counts survive into a re-render once the run records them.

    `gate_baseline_tests` / `gate_baseline_failures` in `run-meta.json` reconstitute a counts-only
    baseline, so the `gate runtime` row states the pin's size and how much of it was already red; a
    recorded per-test mapping is preferred when present; a run that recorded neither reads
    `baseline 0 tests` - and when the counts were hand-backfilled the deviations row says so.
    """
    row = _journal_row("b", arm_naming=ARM_NAMING)
    run_dir, report_path = _recorded_run(tmp_path, [row], arms=["b"], timeouts={"b": 5400})
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    assert "baseline 0 tests" in _row(report_path.read_text(encoding="utf-8"), "gate runtime")

    meta = run_dir / RUN_META_NAME
    recorded = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(
        json.dumps(
            {
                **recorded,
                "gate_baseline_tests": 55,
                "gate_baseline_failures": 6,
                "_backfilled": True,
            }
        ),
        encoding="utf-8",
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    body = report_path.read_text(encoding="utf-8")
    assert "baseline 55 tests, 6 already failing on untouched code" in _row(body, "gate runtime")
    assert "reconstituted from counts alone" in _row(body, "deviations"), "provenance disclosed"

    meta.write_text(
        json.dumps({**recorded, "gate_baseline": {"t1": "pass", "t2": "fail", "t3": "pass"}}),
        encoding="utf-8",
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    body = report_path.read_text(encoding="utf-8")
    assert "baseline 3 tests, 1 already failing on untouched code" in _row(body, "gate runtime")
    capsys.readouterr()  # keep the printed paths off the test output


def test_a_live_gate_baseline_renders_its_counts_in_the_disclosure_table(tmp_path: Path) -> None:
    gate = Gate(enabled=True)
    gate.runtime = "/usr/bin/docker"
    gate.baseline = {"t1": "pass", "t2": "fail", "t3": "pass"}
    body = render_report(
        task=TASK,
        corpus=CORPUS,
        trials={"b": [_usable("b", 2.0)]},
        gate=gate,
        model=None,
        layout="mono",
        run_id="r",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"b": 1},
        deviations=[],
        started_at=0.0,
        arms=("b",),
    )
    assert (
        "| gate runtime | `/usr/bin/docker` · baseline 3 tests, 1 already failing on untouched code |"
        in body
    )


def test_a_rerender_carries_a_recorded_deviation_and_old_runs_stay_silent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Arm X: the mono-confound warning survives to the report once the run records it.

    Recorded into `run-meta.json`'s `deviations` list, it renders in the report's deviations row
    and a `--rerender-from` recovers it; a run that recorded none renders `none`.
    """
    row = _journal_row("b", arm_naming=ARM_NAMING)
    run_dir, report_path = _recorded_run(tmp_path, [row], arms=["b"], timeouts={"b": 5400})
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    assert "confounded" not in report_path.read_text(encoding="utf-8")  # nothing recorded

    confound = (
        "per-category-allocation-v1 declares start_repo='ts-travel-service' and is built for "
        "--layout multirepo. In mono, one search reaches the whole estate, so any discovery "
        "result from this run is confounded."
    )
    meta = run_dir / RUN_META_NAME
    meta.write_text(
        json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "deviations": [confound]}),
        encoding="utf-8",
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    body = report_path.read_text(encoding="utf-8")
    assert confound in _row(
        body, "deviations"
    ), "the recorded deviation renders where deviations live"
    capsys.readouterr()  # keep the printed paths off the test output


def test_a_recorded_operator_install_note_renders_in_the_disclosures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The exposure travels to the reader through the same recorded-deviations slot.

    A dirty-home run records `operator_install_note`'s line into `run-meta.json`'s `deviations`;
    a re-render then shows it in the deviations row. A live render handed no such deviation says
    nothing about one - no note, no invention.
    """
    note = (
        "operator install: /home/op/.claude carries plugins/ and hooks in settings.json, and "
        "the agent arms inherit them"
    )
    assert "operator install:" not in _report(
        tmp_path, b=_trial("ok", "b")
    ), "no note, no invention"

    row = _journal_row("b", arm_naming=ARM_NAMING)
    run_dir, report_path = _recorded_run(
        tmp_path, [row], arms=["b"], timeouts={"b": 5400}, deviations=[note]
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    assert note in _row(report_path.read_text(encoding="utf-8"), "deviations")
    capsys.readouterr()  # keep the printed path off the test output


def test_rerender_reads_the_orchestration_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--rerender-from` reads `orchestration.json` beside the journal, so a re-rendered report states
    the scheduling the run recorded, and a run directory without one says not recorded."""
    rows = [_journal_row(arm, arm_naming=ARM_NAMING) for arm in ("b", "x")]
    run_dir, report_path = _recorded_run(
        tmp_path, rows, arms=["b", "x"], timeouts={"b": 5400, "x": 9000}
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    assert "| arm scheduling | not recorded (run predates the orchestration record) |" in (
        report_path.read_text(encoding="utf-8")
    )

    (run_dir / RECORD_NAME).write_text(
        json.dumps(
            {
                "scheduling": SCHEDULING_CONCURRENT,
                "arm_naming": ARM_NAMING,
                "arms": {"b": {"trials": 1, "error": ""}, "x": {"trials": 1, "error": ""}},
                "overlap_s": 12.0,
            }
        ),
        encoding="utf-8",
    )
    assert _rerender(run_dir, report_path) == EXIT_RERENDERED
    assert "| arm scheduling | concurrent — 2 arms, 12 s overlapping |" in report_path.read_text(
        encoding="utf-8"
    )
    capsys.readouterr()  # keep the printed paths off the test output


def test_the_inert_trial_budget_warning_reaches_this_entry_point_too() -> None:
    """`--arm-x-trial-budget-usd` with no ceiling is inert, and `_run_task` prints the warn-only
    guard's line. The function is
    unit-tested (`test_abx_harness.py`); the only fact here is the call site, pinned by the source
    because no test drives `_run_task` end to end."""
    assert "trial_budget_inert_warning(" in inspect.getsource(abx_benchmark._run_task)


# --- three `abx_harness` facts ------------------------------------------------------------------------


def test_the_arm_runs_under_a_per_trial_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The arm's own session state lands under the run directory, not in `~/.claude`.

    Auto-memory keys its project slug off the worktree's **main checkout**, and every trial
    worktree is a git worktree of one corpus, so arm sessions sharing one configuration directory
    would read what earlier arms wrote on the same benchmark task. A per-trial `CLAUDE_CONFIG_DIR`
    makes that impossible: what an arm writes lands beside its own stream and is auditable there.

    The arm runs in a per-trial container and the launch passes no `env=` at all. The per-trial
    directory is the **bind mount** at the container's `CLAUDE_CONFIG_DIR`
    (`/home/agent/claude-config`): `claude-config-<arm>-<trial>` beside the stream, a directory
    before the launch (docker would otherwise create the mount source as root; a fresh
    configuration directory needs no onboarding, but it must be a directory and not a name). The
    operator's variable is asserted absent.
    """
    from types import SimpleNamespace

    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.arm_container import CONTAINER_CONFIG_DIR

    run_dir = tmp_path / "smoketest-t-21092026T1627"
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen["argv"] = argv
        seen["env_kwarg"] = kwargs.get("env")
        seen["named"] = [argv[i + 1].partition("=")[0] for i, tok in enumerate(argv) if tok == "-e"]
        binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
        for bind in binds:
            host, target = bind.split(":")[:2]
            if target == CONTAINER_CONFIG_DIR:
                # Asserted from inside the launch, because "created afterwards" would read the same
                # from outside and would be a first-run prompt in a headless session.
                seen["config_host"] = Path(host)
                seen["existed_at_launch"] = Path(host).is_dir()
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.processes, "run", fake_run)
    monkeypatch.setenv("AA_A_VARIABLE_OF_THE_OPERATORS", "inherited")
    abx_harness.run_agent_arm(
        Task(id="t", title="t", prompt="p", hypothesis="h"),
        worktree,
        run_dir / "stream-a-1.jsonl",
        None,
        None,
        5,
        runtime="docker",
        credentials={"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
    )
    # The container inherits nothing - the argv names the allow-list only; the
    # values reach the runtime through its client's environment, never through the argv.
    named, client = seen["named"], seen["env_kwarg"]
    assert isinstance(named, list) and isinstance(client, dict)
    assert "AA_A_VARIABLE_OF_THE_OPERATORS" not in named, "the launch inherits nothing"
    assert client["AWS_SECRET_ACCESS_KEY"] == "secret" and "secret" not in seen["argv"]  # type: ignore[operator]
    config_dir = seen["config_host"]
    assert isinstance(config_dir, Path)
    assert config_dir.parent == run_dir, "per run directory, beside the arm's stream"
    assert config_dir.name == "claude-config-a-1", "per trial, named for the arm and the trial"
    assert seen["existed_at_launch"] is True
    argv = seen["argv"]
    assert isinstance(argv, list)
    env = launch_env_of(argv)
    assert env["CLAUDE_CONFIG_DIR"] == CONTAINER_CONFIG_DIR, "the mount's container path"
    assert "AA_A_VARIABLE_OF_THE_OPERATORS" not in env, "nothing of the operator's shell"


def test_the_operator_memory_notice_names_the_auto_memory_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notice names the auto-memory directory the arm is not handed - and
    deletes nothing of the operator's.

    Auto-memory is a channel that needs no hook at all. Naming the directory is
    what lets an operator see, per trial, which store the arm did *not* get.
    """
    import re

    from autonomous_agent.harness.abx_harness import operator_memory_notice

    def git(*args: str, cwd: Path) -> None:
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
        )

    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    main = tmp_path / "train-ticket"
    main.mkdir()
    git("init", "-q", cwd=main)
    (main / "f").write_text("1", encoding="utf-8")
    git("add", "f", cwd=main)
    git("commit", "-q", "-m", "i", cwd=main)
    wt = tmp_path / "wt-a-1"
    git("worktree", "add", "-q", str(wt), cwd=main)

    notice = operator_memory_notice(wt)
    # The slug rule, spelled out here rather than imported: it is Claude Code's
    # (`/home/ec2-user/.cache/lorekeeper-corpora/train-ticket` ->
    # `-home-ec2-user--cache-lorekeeper-corpora-train-ticket`), and a test that called the
    # harness's own helper would agree with it by construction.
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(main))
    expected = Path.home() / ".claude" / "projects" / slug / "memory"
    assert "auto-memory" in notice
    assert str(expected) in notice
    assert "not handed over" in notice
    assert not (main / ".remember").exists(), "reported, never deleted - and never created"

    (main / ".remember").mkdir()
    both = operator_memory_notice(wt)
    assert str(main / ".remember") in both and str(expected) in both
    assert (main / ".remember").is_dir(), "reported, never deleted"
    # A tree with no main checkout to key a slug off says nothing at all.
    assert operator_memory_notice(main) == ""
    assert operator_memory_notice(tmp_path / "nowhere") == ""


def test_outside_reach_is_recorded_on_the_trial_and_marks_it(tmp_path: Path) -> None:
    """The isolation scan's count rides on the journal row and marks the trial.

    Exactly the treatment a non-zero hook-injection count already gets - an `ok` becomes an `error`,
    a trial that already failed keeps its status and gains the fact - because a contaminated control
    is not a control either way. Two things it must *not* do: claim a zero for a row without the
    scan (`None` is *not recorded*, the `sandbox` and `complete` rule), and mark a trial for the
    benign `own_session` channel, which carries nothing from another context.
    """
    from autonomous_agent.harness.abx_harness import _record_outside_reach

    # `joinpath` for the reason `test_arm_isolation._Run` spells out: a synthetic tree in the
    # harness's layout, not a path into the recorded corpus.
    run_dir = tmp_path.joinpath("repo", "project", "runs", "smoketest-task-v1-21092026T1700")
    worktree = run_dir / "wt-a-1"
    worktree.mkdir(parents=True)
    memory = tmp_path / "home" / ".claude" / "projects" / "-corpus" / "memory" / "MEMORY.md"

    def call(**payload: object) -> str:
        return json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [{"type": "tool_use", "id": "t", "name": "Read", **payload}]
                },
            }
        )

    reaching = run_dir / "stream-a-1.jsonl"
    reaching.write_text(
        "\n".join([call(input={"file_path": str(memory)}), call(input={"file_path": str(memory)})]),
        encoding="utf-8",
    )
    clean = run_dir / "stream-b-1.jsonl"
    clean.write_text(
        call(input={"file_path": str(run_dir / "wt-b-1" / "pom.xml")}), encoding="utf-8"
    )

    assert Trial(task_id="t", arm="a", trial=1, status="ok").outside_reach is None, "not recorded"
    row = Trial.from_dict(Trial(task_id="t", arm="a", trial=1, status="ok").as_dict())
    assert row.outside_reach is None
    assert "outside_reach" in Trial(task_id="t", arm="a", trial=1, status="ok").as_dict()
    legacy = Trial(task_id="t", arm="a", trial=1, status="ok").as_dict()
    del legacy["outside_reach"]
    assert Trial.from_dict(legacy).outside_reach is None, "an absent field claims nothing"

    marked = Trial(task_id="t", arm="a", trial=1, status="ok")
    _record_outside_reach(marked, reaching, worktree)
    assert marked.outside_reach == 2
    assert marked.status == "error" and "outside its worktree" in marked.reason
    assert "operator_memory" in marked.reason, "the row says which channel"
    assert Trial.from_dict(marked.as_dict()).outside_reach == 2

    failed = Trial(task_id="t", arm="a", trial=1, status="timeout")
    failed.reason = "exceeded 5400s"
    _record_outside_reach(failed, reaching, worktree)
    assert failed.status == "timeout", "a trial that already failed keeps its status"
    assert failed.reason.startswith("exceeded 5400s") and "outside its worktree" in failed.reason

    isolated = Trial(task_id="t", arm="b", trial=1, status="ok")
    _record_outside_reach(isolated, clean, worktree.with_name("wt-b-1"))
    assert isolated.outside_reach == 0 and isolated.status == "ok" and isolated.reason == ""

    absent = Trial(task_id="t", arm="b", trial=2, status="ok")
    _record_outside_reach(absent, run_dir / "stream-b-2.jsonl", worktree.with_name("wt-b-2"))
    assert absent.outside_reach is None, "no transcript scanned is *not recorded*, not a zero"
    assert absent.status == "ok", "and never a mark: nothing was read to mark it with"


# --- the benchmark's names -----------------------------------------------------------------------
#
# The module is `abx_benchmark.py`: its report `ABX_BENCHMARK_REPORT.md`,
# its flow document `ABX_BENCHMARK_FLOW.md`, its run ids `benchmark-<task>-<stamp>`, its verdict line
# `benchmark: PASS|FAIL (exit n)`. A recorded run directory keeps the files it was written with, so the
# legacy names (`LEGACY_REPORT_NAME`, `abx_flow.LEGACY_FLOW_NAME`) are read when the current ones are
# absent - by the recorded-runs helpers and by a re-render, which writes the current names beside them.
# The legacy module name has no shim.


def _benchmark_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, status: str, run_id: str | None
) -> tuple[int, Path]:
    """`abx_benchmark.main` on arm A, `--no-sandbox`, `--skip-maven`, every pre-spend seam faked and the
    trial a stand-in whose row carries `status` - the activity-events driver's shape. Returns the exit
    code and the runs root, so the caller reads the run directory the harness named."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    runs = tmp_path / "runs"
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", lambda *a, **k: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)

    def fake_trial(task: Task, arm: str, trial: int, *args: object, **kwargs: object) -> Trial:
        row = Trial(task_id=task.id, arm=arm, trial=trial, status=status)
        row.metrics = Metrics(wall_clock_s=1.0)
        if status != "ok":
            row.reason = "stand-in failure"
        return row

    monkeypatch.setattr(abx_benchmark, "run_trial", fake_trial)
    argv = [*LAUNCH, "--arm", "a", "--layout", "mono", "--no-sandbox", "--skip-maven"]
    if run_id is not None:
        argv += ["--run-id", run_id]
    argv += ["--report", str(tmp_path / "r.md")]
    return abx_benchmark.main(argv), runs


def test_the_benchmark_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The names, and a run id the harness builds without `--run-id` starts with the prefix."""
    assert REPORT_NAME == harness_config.default("report_name")
    assert LEGACY_REPORT_NAME == "ABX_SMOKETEST_REPORT.md"
    assert abx_flow.FLOW_NAME == "ABX_BENCHMARK_FLOW.md"
    assert abx_flow.LEGACY_FLOW_NAME == "ABX_SMOKETEST_FLOW.md"
    assert RUN_ID_PREFIX == harness_config.default("run_id_prefix")
    # The recorded-runs helpers read the same names, the one the harness writes first and the
    # legacy one last (no heavy import there).
    assert (REPORT_NAMES[0], REPORT_NAMES[-1]) == (REPORT_NAME, LEGACY_REPORT_NAME)
    assert len(set(REPORT_NAMES)) == len(REPORT_NAMES)
    assert FLOW_NAMES == (abx_flow.FLOW_NAME, abx_flow.LEGACY_FLOW_NAME)
    assert (ROOT / "autonomous_agent" / "harness" / "arm_run.py").is_file()

    code, runs = _benchmark_drive(tmp_path, monkeypatch, status="ok", run_id=None)
    assert code == EXIT_OK
    [run_dir] = [p for p in runs.iterdir() if p.is_dir()]
    assert run_dir.name.startswith(f"{RUN_ID_PREFIX}{TASK.id}-"), run_dir.name
    assert not run_dir.name.startswith("smoketest-")
    assert (run_dir / FLOW_NAME).is_file(), "the flow document carries the new name"


def test_the_verdict_line_says_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`<verdict word>: PASS` on exit 0, `<verdict word>: FAIL (exit 1)` on a failed trial, never
    `smoke test:`."""
    code, _ = _benchmark_drive(tmp_path, monkeypatch, status="ok", run_id="pass")
    err = capsys.readouterr().err
    assert code == EXIT_OK, err
    assert f"{abx_benchmark.VERDICT_WORD}: PASS" in err, err
    assert "smoke test:" not in err, err

    code, _ = _benchmark_drive(tmp_path, monkeypatch, status="error", run_id="fail")
    err = capsys.readouterr().err
    assert code == EXIT_TRIAL_FAILED, err
    assert f"{abx_benchmark.VERDICT_WORD}: FAIL (exit {EXIT_TRIAL_FAILED})" in err, err
    assert "smoke test:" not in err, err


def test_a_legacy_run_directory_is_still_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run directory holding only `ABX_SMOKETEST_REPORT.md` / `ABX_SMOKETEST_FLOW.md`: the recorded-runs
    helpers find them (and prefer the current name once it exists); `--rerender-from` writes the
    current names beside them and exits 5."""
    run_dir, _journal = _recorded_run(tmp_path, [_usable("b", 2.0).as_dict()])
    legacy_report = run_dir / LEGACY_REPORT_NAME
    legacy_flow = run_dir / LEGACY_FLOW_NAME
    legacy_report.write_text("# legacy report\n", encoding="utf-8")
    legacy_flow.write_text("# legacy flow\n", encoding="utf-8")
    handle = RunDir(run_dir.name, run_dir)
    assert handle.report() == legacy_report
    assert handle.flow() == legacy_flow

    new_report = run_dir / REPORT_NAME
    code = abx_benchmark.main(["--rerender-from", str(run_dir), "--report", str(new_report)])
    assert code == EXIT_RERENDERED == 5
    assert new_report.is_file() and new_report.read_text(encoding="utf-8").startswith("# A/B/X ")
    assert (run_dir / FLOW_NAME).is_file(), "the flow re-render writes the new name"
    assert (
        legacy_report.read_text(encoding="utf-8") == "# legacy report\n"
    ), "the legacy file is kept"
    assert legacy_flow.read_text(encoding="utf-8") == "# legacy flow\n"
    assert handle.report() == new_report, "the new name wins once present"
    assert handle.flow() == run_dir / FLOW_NAME
    assert f"report: {new_report}" in capsys.readouterr().err

    empty = tmp_path / "neither"
    empty.mkdir()
    with pytest.raises(pytest.skip.Exception):
        RunDir(empty.name, empty).report()
    with pytest.raises(pytest.skip.Exception):
        RunDir(empty.name, empty).flow()


# --- the arm observer -------------------------------------------------------------------------------
#
# The orchestrator sets `args.arm_observer` (`extensions.agentcore.progress.
# ArmProgress`) on the harness namespace and the per-arm job inside `_run_task` reports to it, so a
# status read shows each arm's state while it runs; this
# module never imports `extensions.agentcore` for that (`test_agentcore_backend_switch` pins the
# module level), so the observer here is a plain callable.


def test_per_arm_job_reports_to_the_arm_observer_and_survives_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The per-arm job calls `args.arm_observer(arm, "running", trial=n)` before each trial and
    `args.arm_observer(arm, <status>, trial=n, gate=<gate summary>)` after it, in that order trial
    after trial (arm A, `--trials 2`: the ungrounded arm, so the pre-spend store probe - whose fixture
    answers `initialize` only - is not asked); an observer that raises costs nothing - one stderr line
    per call, the journal and the exit code unchanged; the CLI's namespace has no such attribute and is
    what every other driver here runs."""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    runs = tmp_path / "runs"
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", lambda *a, **k: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    gate = "2 services; 9 tests; 0 failing; 0 regressions"
    gates = {1: gate, 2: ""}
    statuses = {1: "ok", 2: "error"}

    def fake_trial(task: Task, arm: str, trial: int, *args: object, **kwargs: object) -> Trial:
        row = Trial(task_id=task.id, arm=arm, trial=trial, status=statuses[trial])
        row.metrics = Metrics(wall_clock_s=1.0)
        row.score.gate_summary = gates[trial]
        return row

    monkeypatch.setattr(abx_benchmark, "run_trial", fake_trial)

    def drive(run_id: str, observer: Any) -> int:
        report = tmp_path / f"{run_id}.md"
        args = build_parser().parse_args(
            [*LAUNCH, "--arm", "a", "--trials", "2", "--layout", "mono", "--no-sandbox"]
            + ["--skip-maven", "--run-id", run_id, "--report", str(report)]
        )
        args.price_list_client = None
        args.arm_observer = observer
        return abx_benchmark._run_task(args, args.tasks[0], report)

    calls: list[tuple[str, str, dict[str, Any]]] = []

    def observer(arm: str, state: str, **cells: Any) -> None:
        calls.append((arm, state, dict(cells)))

    assert drive("observed", observer) == EXIT_TRIAL_FAILED, "trial 2's row is `error`"
    assert calls == [
        ("a", "running", {"trial": 1}),
        ("a", "ok", {"trial": 1, "gate": gate}),
        ("a", "running", {"trial": 2}),
        ("a", "error", {"trial": 2, "gate": ""}),
    ], calls

    def failing(arm: str, state: str, **cells: Any) -> None:
        raise RuntimeError("observer down")

    capsys.readouterr()
    statuses[2] = "ok"
    assert drive("unobserved", failing) == EXIT_OK, "a raising observer costs nothing"
    err = capsys.readouterr().err
    assert err.count("arm observer failed") == 4, err
    assert "observer down" in err
    rows = (runs / "unobserved" / JOURNAL_NAME).read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2, "both trials journalled"
    assert not hasattr(
        build_parser().parse_args(["--arm", "a"]), "arm_observer"
    ), "the CLI has none"


def test_run_meta_records_the_role_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run-meta.json` →
    `role_settings` says what budget each role ran with — per role `{effort, max_tokens, read_timeout}`
    from `Settings.from_env(os.environ).built_model(role)` plus the two child-context values — so a
    run's record names its own knobs. `role_settings_record` never raises: an environment
    `Settings.from_env` refuses (no `LOREKEEPER_PYTHON`, a misspelt level) records `None`, and so does a
    writer that is not handed one."""
    from autonomous_agent.config import ROLE_TIERS
    from autonomous_agent.harness.arm_run import role_settings_record

    env = {
        "LOREKEEPER_PYTHON": "/x",
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        # `high`, distinct from every role's default `medium`.
        "AA_EFFORT_ARCHITECT_DESIGN": "high",
        "AA_CHILD_CONTEXT_CLEAR_AT": "100000",
        "AA_CHILD_CONTEXT_KEEP_TURNS": "6",
    }
    record = role_settings_record(env)
    assert record is not None
    # Plus `retry_backoff`, the waits of the two retry budgets.
    assert set(record) == {
        *ROLE_TIERS,
        "child_context_clear_at",
        "child_context_keep_turns",
        "retry_backoff",
    }
    assert record["child_context_clear_at"] == 100_000
    assert record["child_context_keep_turns"] == 6
    for role in ROLE_TIERS:
        # Plus the resolved `model_id` and every `RoleModel` `*_note`.
        assert set(record[role]) == {
            "effort",
            "max_tokens",
            "read_timeout",
            "model_id",
            "effort_note",
            "thinking_note",
            "max_tokens_note",
            # The two retry budgets.
            "retry_attempts",
            "service_retry_attempts",
        }, role
        assert isinstance(record[role]["max_tokens"], int)
        assert isinstance(record[role]["read_timeout"], int)
    assert record["architect_design"]["effort"] == "high"
    # `developer` and `business` read their role default, `medium`.
    assert record["business"]["effort"] == "medium" and record["developer"]["effort"] == "medium"
    assert {record[role]["model_id"] for role in ROLE_TIERS} == {"us.anthropic.claude-fable-5-2"}
    # `{}` alone would read the operator's `autonomous_agent.toml` (`AA_CONFIG`'s default), so the
    # refusal is driven with an absent file: no `LOREKEEPER_PYTHON` anywhere.
    assert (
        role_settings_record({"AA_CONFIG": str(tmp_path / "absent.toml")}) is None
    ), "no LOREKEEPER_PYTHON: recorded as None, not raised"
    assert role_settings_record({**env, "AA_EFFORT": "meduim"}) is None

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run_meta(
        run_dir,
        started_at=0.0,
        task=TASK,
        corpus=CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=THREE,
        timeouts={},
        deviations=[],
        role_settings=record,
    )
    meta = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["role_settings"] == record
    bare = tmp_path / "bare"
    bare.mkdir()
    _write_run_meta(
        bare,
        started_at=0.0,
        task=TASK,
        corpus=CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=THREE,
        timeouts={},
        deviations=[],
    )
    assert json.loads((bare / RUN_META_NAME).read_text(encoding="utf-8"))["role_settings"] is None
    # `_run_task` hands the writer the operator's environment, beside `agent_timeout_source`.
    source = inspect.getsource(abx_benchmark._run_task)
    assert "role_settings=role_settings_record(os.environ)" in source
