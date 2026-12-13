"""The usage disagreement names its roles, and the per-role rows hold the researchers.

The harvest exceeds the `GraphResult` by exactly the researcher Agents' tokens (they report to the
ledger and never to the graph); nothing is harvested twice. So: a `researchers` row in the per-role
usage, the warning names the excess or shortfall per row, and a check that the rows add up to the
reported cost and names the record that cost is priced over.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.activity import usage_by_role as harvested_by_role
from autonomous_agent.harness import accounting, plan_measures
from autonomous_agent.harness.abx_harness import _usage_audit, usage_audit_warning
from autonomous_agent.harness.accounting import (
    RESEARCHERS_ROW,
    harvest_rows,
    usage_from_role_harvest,
)

MODEL = "us.anthropic.claude-opus-5"


def _strands(inp: int, out: int, read: int = 0, write: int = 0) -> dict[str, int]:
    return {
        "inputTokens": inp,
        "outputTokens": out,
        "cacheReadInputTokens": read,
        "cacheWriteInputTokens": write,
    }


def _event(usage: dict[str, int], *, retry: bool = False) -> Any:
    agent = SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage=usage))
    return SimpleNamespace(agent=agent, exception=None, retry=retry)


def _graph(**nodes: dict[str, int]) -> Any:
    return SimpleNamespace(
        results={node: SimpleNamespace(accumulated_usage=usage) for node, usage in nodes.items()}
    )


def test_a_retried_call_is_harvested_once() -> None:
    """A retry fires the hook again with the same cumulative figure: stored, never added."""
    ledger: dict[str, Any] = {}
    recorder = RoleActivityRecorder("business", ledger)
    recorder._after_model_call(_event(_strands(100, 10), retry=True))
    recorder._after_model_call(_event(_strands(100, 10)))
    recorder._after_invocation(_event(_strands(100, 10)))

    assert harvested_by_role(ledger)["business"]["outputTokens"] == 10
    assert usage_from_role_harvest(harvested_by_role(ledger)).output_tokens == 10


def test_one_researcher_has_its_row_and_the_rows_sum_to_the_harvest() -> None:
    harvest = {
        "business": _strands(10, 100, 1000, 50),
        "business[research-1.1]": _strands(3, 40, 300, 20),
    }
    rows = accounting.usage_by_role(_graph(business=harvest["business"]), harvest=harvest)

    assert rows[RESEARCHERS_ROW] == {
        "input_tokens": 3,
        "output_tokens": 40,
        "cache_read_tokens": 300,
        "cache_creation_tokens": 20,
    }
    total = usage_from_role_harvest(harvest)
    for counter in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
        assert sum(row[counter] for row in rows.values()) == getattr(total, counter)


def test_no_researcher_no_row() -> None:
    harvest = {"business": _strands(10, 100)}
    rows = accounting.usage_by_role(_graph(business=harvest["business"]), harvest=harvest)
    assert RESEARCHERS_ROW not in rows
    assert RESEARCHERS_ROW not in accounting.usage_by_role(_graph(business=harvest["business"]))


def test_harvest_rows_fold_labels_into_the_rows_names() -> None:
    rows = harvest_rows(
        {
            "architect_design": _strands(1, 10),
            "architect_design[segment-1]": _strands(1, 5),
            "architect_design[research-2.1]": _strands(1, 7),
            "business[research-1.2]": _strands(1, 3),
            "developer[S-1]": _strands(1, 20),
            "developer[integration]": _strands(1, 2),
            "developer[test_preflight]": _strands(1, 1),
        }
    )
    assert {name: row["output_tokens"] for name, row in rows.items()} == {
        "architect_design": 15,
        RESEARCHERS_ROW: 10,
        "developer": 20,
        "developer[integration]": 2,
        "developer[test_preflight]": 1,
    }


def test_the_audit_and_the_warning_name_the_difference_per_role() -> None:
    harvest = {
        "business": _strands(10, 100),
        "business[research-1.1]": _strands(3, 40),
        "developer[S-1]": _strands(5, 60),
    }
    graph_rows = {
        "business": {"input_tokens": 10, "output_tokens": 100},
        "developer": {"input_tokens": 5, "output_tokens": 90},
        RESEARCHERS_ROW: {"input_tokens": 3, "output_tokens": 40},
    }
    graph = accounting.Usage(input_tokens=15, output_tokens=190)
    audit = _usage_audit(
        graph,
        usage_from_role_harvest(harvest),
        graph_by_role=graph_rows,
        harvest_by_role=harvest,
    )

    assert audit["by_role"] == {
        RESEARCHERS_ROW: {"graph": 0, "harvest": 43, "difference": 43},
        "developer": {"graph": 95, "harvest": 65, "difference": -30},
    }
    line = usage_audit_warning("task", "x", 1, audit)
    assert "USAGE DISAGREEMENT" in line
    assert "researchers +43" in line and "developer -30" in line
    assert "business" not in line.split("Per role", 1)[1].split(".", 1)[0]


def test_the_audit_without_per_role_records_is_unchanged() -> None:
    graph = accounting.Usage(input_tokens=15, output_tokens=190)
    audit = _usage_audit(graph, usage_from_role_harvest({"business": _strands(15, 200)}))
    assert "by_role" not in audit
    assert "Per role" not in usage_audit_warning("task", "x", 1, audit)


def _journal(tmp_path: Path, *, cost: float | None, basis: str, researchers: bool) -> Path:
    by_role = {
        "business": {"input_tokens": 1000, "output_tokens": 500},
        "developer": {"input_tokens": 3000, "output_tokens": 700},
    }
    if researchers:
        by_role[RESEARCHERS_ROW] = {"input_tokens": 2000, "output_tokens": 300}
    row = {
        "arm": "x",
        "bedrock_cost_usd": cost,
        "pricing_basis": basis,
        "metrics": {"usage": {"by_role": by_role, "models_configured": [MODEL]}},
    }
    path = tmp_path / "trials.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _priced(inp: int, out: int) -> float:
    return accounting.aggregate_cost_usd(
        accounting.Usage(input_tokens=inp, output_tokens=out), MODEL
    )


def test_the_rows_add_up_to_the_reported_cost(tmp_path: Path) -> None:
    cost = round(_priced(6000, 1500), 4)
    check = plan_measures.role_rows_check(
        _journal(tmp_path, cost=cost, basis="role_harvest", researchers=True)
    )
    assert check["adds_up"] is True
    assert check["basis"] == "role_harvest"
    assert abs(check["rows_usd"] - cost) < 0.01
    line = plan_measures.render_role_check(check)
    assert "role_harvest" in line and "add up" in line


def test_rows_that_do_not_add_up_name_the_difference(tmp_path: Path) -> None:
    cost = round(_priced(6000, 1500), 4)
    check = plan_measures.role_rows_check(
        _journal(tmp_path, cost=cost, basis="role_harvest", researchers=False)
    )
    assert check["adds_up"] is False
    assert abs(check["difference_usd"] + _priced(2000, 300)) < 0.01
    assert "do not add up" in plan_measures.render_role_check(check)


def test_a_row_without_a_cost_is_not_checked(tmp_path: Path) -> None:
    check = plan_measures.role_rows_check(
        _journal(tmp_path, cost=None, basis="stream_accumulation", researchers=False)
    )
    assert check["adds_up"] is None and check["reported_usd"] is None
