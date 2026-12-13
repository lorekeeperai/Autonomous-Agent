"""Arm X is priced over the ledger harvest.

A `GraphResult` carries the four role Agents only, so a row's ledger harvest can bill more tokens than
its graph, the difference being the researcher Agents. Verified in one test with numbered groups: (1) a
row whose harvest outranks its graph is priced over the harvest, the graph figure beside it, and
round-trips; (2) every other row stays on the graph; (3) the crash-path floor reads `role_harvest` with
no graph figure; (4) `summarise` follows the basis; (5) the statistics block (rendered at more than one
trial per arm) and the report body name it, and the H10 finding names the researcher Agents; (6) the
gotchas carry the feature.

Every figure is synthetic - counters as literals, a `tmp_path` run directory - never a recorded run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from autonomous_agent.harness.abx_harness import (
    PIPELINE_ARM,
    PRICING_BASIS_GRAPH,
    PRICING_BASIS_HARVEST,
    SINGLE_AGENT_ARM,
    Trial,
    _usage_audit,
    harvest_outranks_graph,
    modelled_spend,
    pricing_usage,
    record_bedrock_cost,
    summarise,
)
from autonomous_agent.harness.accounting import (
    STATIC_TABLE_SOURCE,
    TOKEN_SOURCE_ROLE_HARVEST,
    attribute_to_configured_model,
    per_model_cost_usd,
)
from autonomous_agent.harness.arm_run import _bedrock_cost
from tests.harness import test_abx_benchmark, test_benchmark_statistics
from tests.harness.test_abx_harness import (
    _FABLE,
    _T1045_GRAPH,
    _T1045_HARVEST,
    _arm_x_row,
    _counted,
    _trial,
)

ROOT = Path(__file__).resolve().parents[2]

GRAPH_BILLED = 162_974_939
HARVEST_BILLED = 167_847_013


def _priced(row: Trial) -> Trial:
    record_bedrock_cost(row, model=_FABLE)
    return row


def test_exit_criteria_arm_x_priced_over_the_ledger_harvest(tmp_path: Path) -> None:
    # --- 1. the harvest outranks the graph: priced over it, the graph figure kept, round-tripped --
    row = _priced(_arm_x_row())
    graph_only = _priced(_arm_x_row(harvest=None))
    assert harvest_outranks_graph(row)
    assert row.pricing_basis == PRICING_BASIS_HARVEST
    assert row.bedrock_cost_usd_graph == graph_only.bedrock_cost_usd
    assert row.bedrock_cost_usd is not None and row.bedrock_cost_usd_graph is not None
    assert row.bedrock_cost_usd > row.bedrock_cost_usd_graph
    assert row.bedrock_cost_usd == per_model_cost_usd(pricing_usage(row)[0])
    assert row.metrics.usage.billed_tokens == GRAPH_BILLED, "the row's own usage stays the graph's"
    assert pricing_usage(row)[0].billed_tokens == HARVEST_BILLED
    back = Trial.from_dict(json.loads(json.dumps(row.as_dict())))
    assert (back.bedrock_cost_usd, back.bedrock_cost_usd_graph, back.pricing_basis) == (
        row.bedrock_cost_usd,
        row.bedrock_cost_usd_graph,
        PRICING_BASIS_HARVEST,
    )
    assert pricing_usage(back)[0].billed_tokens == HARVEST_BILLED

    # --- 2. every other row stays on the graph --------------------------------------------------
    smaller = {**_T1045_GRAPH, "output_tokens": _T1045_GRAPH["output_tokens"] - 1}
    unmeasured = _arm_x_row()
    unmeasured.usage_audit = {**unmeasured.usage_audit, "measured": False}
    unaudited = _arm_x_row()
    unaudited.usage_audit = {"audited": False, "source": "graph_result", "detail": "none"}
    for case in (
        _arm_x_row(harvest=_T1045_GRAPH),
        _arm_x_row(harvest=smaller),
        _arm_x_row(harvest=None),
        unmeasured,
        unaudited,
        _arm_x_row(models=(_FABLE, "us.anthropic.claude-opus-5")),
    ):
        _priced(case)
        assert case.pricing_basis == PRICING_BASIS_GRAPH, case.usage_audit
        assert case.bedrock_cost_usd == case.bedrock_cost_usd_graph
    older = Trial.from_dict(
        {
            k: v
            for k, v in row.as_dict().items()
            if k not in ("bedrock_cost_usd_graph", "pricing_basis")
        }
    )
    assert (older.bedrock_cost_usd_graph, older.pricing_basis) == (None, "")
    assert pricing_usage(older)[0] is older.metrics.usage

    # --- 3. the crash-path floor: already the harvest, no graph figure ----------------------------
    crashed = _trial(PIPELINE_ARM, 3, status="error")
    floor = _counted(_T1045_HARVEST, TOKEN_SOURCE_ROLE_HARVEST)
    floor.partial = True
    attribute_to_configured_model(floor, {"developer": _FABLE})
    crashed.metrics.usage = floor
    crashed.usage_audit = _usage_audit(None, floor, source=TOKEN_SOURCE_ROLE_HARVEST)
    _priced(crashed)
    assert crashed.pricing_basis == PRICING_BASIS_HARVEST and crashed.bedrock_cost_usd_graph is None
    assert modelled_spend([crashed]).is_floor

    # --- 4. summarise follows the basis ----------------------------------------------------------
    block = summarise([row])[PIPELINE_ARM]
    assert block["billed_tokens_total"] == HARVEST_BILLED
    assert block["pricing_bases"] == [PRICING_BASIS_HARVEST]
    assert block["modelled_cost"]["basis"] == PRICING_BASIS_HARVEST

    # --- 5. both reports name the basis; H10 names the researcher Agents -------------------------
    # The statistics block renders at two trials for an arm.
    block = test_benchmark_statistics._block(
        test_benchmark_statistics._render(
            tmp_path, [row, graph_only, test_benchmark_statistics._trial(SINGLE_AGENT_ARM)]
        )
    )
    note = next(line for line in block.splitlines() if "Modelled, not billed" in line)
    assert "`role_harvest` (the ledger harvest)" in note and "researcher Agents" in note
    usd, how = _bedrock_cost(row)
    assert (usd, how) == (
        row.bedrock_cost_usd,
        f"per-model; {STATIC_TABLE_SOURCE}; over the ledger harvest",
    )
    name = "sample-task-x-1"
    test_abx_benchmark._research_trace(
        tmp_path,
        name,
        [{"role": "business", "job": 1, "model_calls": 69, "output_tokens": 103_556}],
    )
    row.artifacts["aa_run_dir"] = f"/nonexistent/{name}"
    body = test_abx_benchmark._report(tmp_path, b=test_abx_benchmark._trial(arm="b"), x=row)
    assert f"(per-model; {STATIC_TABLE_SOURCE}; over the ledger harvest)" in body
    assert f"**{HARVEST_BILLED:,}**" in body
    assert (
        f"${row.bedrock_cost_usd_graph:.2f} over the graph, ${row.bedrock_cost_usd:.2f} over the harvest"
        in body
    )
    assert "researcher Agents" in body and "not a defect" in body

    # --- 6. the gotchas carry a paragraph for the feature -----------------------------------------
    for doc, words in (
        ("docs/gotchas.md", ("ledger harvest", "researcher Agents", "bedrock_cost_usd_graph")),
    ):
        text = (ROOT / doc).read_text(encoding="utf-8")
        paragraphs = re.split(r"\n\s*\n", text)
        brackets = [p for p in paragraphs if all(w in p for w in words)]
        assert brackets, f"criterion 6: {doc} carries no paragraph for the feature"
        for w in words:
            assert any(w in p for p in brackets), f"criterion 6: no bracket in {doc} names {w!r}"
