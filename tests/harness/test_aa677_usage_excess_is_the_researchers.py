"""An excess that is exactly the researchers' row is a note, not a warning.

The researcher Agents report their tokens to the ledger and never to the ``GraphResult``, so on
every run whose roles dispatched research the per-role harvest exceeds the graph total by their
row. ``USAGE DISAGREEMENT (excess)`` is kept for the case where a per-call record holds tokens
nobody can place:

* when the harvest exceeds the graph by exactly the ``researchers`` row and no other row differs,
  the line is a ``note:`` that names the row and both totals - no ``WARNING``, no
  ``USAGE DISAGREEMENT``;
* any other disagreement keeps the warning;
* the trial row records ``billed_tokens_harvest`` beside the graph's ``billed_tokens``, since the
  cost of such a row is priced over the harvest; the facts dump carries it.

Hermetic.
"""

from __future__ import annotations

import json
from typing import Any

from autonomous_agent.harness import accounting, flow_facts
from autonomous_agent.harness.abx_harness import Trial, _usage_audit, usage_audit_warning
from autonomous_agent.harness.accounting import (
    RESEARCHERS_ROW,
    TOKEN_SOURCE_GRAPH,
    usage_from_role_harvest,
)


def _strands(inp: int, out: int, read: int = 0, write: int = 0) -> dict[str, int]:
    return {
        "inputTokens": inp,
        "outputTokens": out,
        "cacheReadInputTokens": read,
        "cacheWriteInputTokens": write,
    }


def _audit(
    harvest: dict[str, dict[str, int]], graph_rows: dict[str, dict[str, int]]
) -> dict[str, Any]:
    graph = accounting.Usage(
        input_tokens=sum(
            r.get("input_tokens", 0) for n, r in graph_rows.items() if n != RESEARCHERS_ROW
        ),
        output_tokens=sum(
            r.get("output_tokens", 0) for n, r in graph_rows.items() if n != RESEARCHERS_ROW
        ),
        token_source=TOKEN_SOURCE_GRAPH,
    )
    return _usage_audit(
        graph,
        usage_from_role_harvest(harvest),
        source=TOKEN_SOURCE_GRAPH,
        graph_by_role=graph_rows,
        harvest_by_role=harvest,
    )


#: The harvest holds the two researchers' 43 + 21 billed tokens the graph never saw; nothing else differs.
ONLY_RESEARCHERS = _audit(
    {
        "business": _strands(10, 100),
        "business[research-1.1]": _strands(3, 40),
        "architect_design[research-2.1]": _strands(1, 20),
        "developer[S-1]": _strands(5, 60),
    },
    {
        "business": {"input_tokens": 10, "output_tokens": 100},
        "developer": {"input_tokens": 5, "output_tokens": 60},
        RESEARCHERS_ROW: {"input_tokens": 4, "output_tokens": 60},
    },
)


def test_the_premise_the_excess_is_the_researchers_row() -> None:
    assert ONLY_RESEARCHERS["agrees"] is False
    assert ONLY_RESEARCHERS["by_role"] == {
        RESEARCHERS_ROW: {"graph": 0, "harvest": 64, "difference": 64}
    }
    billed = ONLY_RESEARCHERS["billed_tokens"]
    assert billed["harvest"] - billed["graph"] == 64


def test_an_excess_that_is_exactly_the_researchers_is_a_note() -> None:
    line = usage_audit_warning("tiny-task", "x", 1, ONLY_RESEARCHERS)
    assert line.startswith("[tiny-task] arm x trial 1: > note: ")
    assert "WARNING" not in line and "USAGE DISAGREEMENT" not in line
    assert f"`{RESEARCHERS_ROW}`" in line and "64" in line
    billed = ONLY_RESEARCHERS["billed_tokens"]
    assert str(billed["graph"]) in line and str(billed["harvest"]) in line
    assert "priced over the harvest" in line


def test_another_row_differing_keeps_the_warning() -> None:
    audit = _audit(
        {
            "business": _strands(10, 100),
            "business[research-1.1]": _strands(3, 40),
            "developer[S-1]": _strands(5, 90),
        },
        {
            "business": {"input_tokens": 10, "output_tokens": 100},
            "developer": {"input_tokens": 5, "output_tokens": 60},
            RESEARCHERS_ROW: {"input_tokens": 3, "output_tokens": 40},
        },
    )
    line = usage_audit_warning("tiny-task", "x", 1, audit)
    assert "WARNING: USAGE DISAGREEMENT (excess)" in line
    assert "researchers +43" in line and "developer +30" in line


def test_an_excess_without_per_role_records_keeps_the_warning() -> None:
    graph = accounting.Usage(input_tokens=15, output_tokens=160)
    audit = _usage_audit(graph, usage_from_role_harvest({"business": _strands(15, 200)}))
    assert "WARNING: USAGE DISAGREEMENT (excess)" in usage_audit_warning("t", "x", 1, audit)


def test_a_shortfall_keeps_the_warning() -> None:
    audit = _audit(
        {"business": _strands(10, 100), "developer[S-1]": _strands(5, 30)},
        {
            "business": {"input_tokens": 10, "output_tokens": 100},
            "developer": {"input_tokens": 5, "output_tokens": 60},
        },
    )
    assert "WARNING: USAGE DISAGREEMENT (shortfall)" in usage_audit_warning("t", "x", 1, audit)


def test_an_excess_larger_than_the_researchers_row_keeps_the_warning() -> None:
    audit = json.loads(json.dumps(ONLY_RESEARCHERS))
    audit["billed_tokens"]["harvest"] += 5  # tokens no row accounts for
    assert "WARNING: USAGE DISAGREEMENT (excess)" in usage_audit_warning("t", "x", 1, audit)


# --- the row and the dump -------------------------------------------------------------------------


def test_the_row_records_the_harvests_billed_tokens_beside_the_graphs() -> None:
    trial = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    trial.metrics.usage = accounting.Usage(
        input_tokens=15, output_tokens=160, token_source=TOKEN_SOURCE_GRAPH
    )
    trial.usage_audit = ONLY_RESEARCHERS
    row = json.loads(json.dumps(trial.as_dict()))
    assert row["metrics"]["usage"]["billed_tokens"] == 175
    assert row["billed_tokens_harvest"] == ONLY_RESEARCHERS["billed_tokens"]["harvest"] == 239
    again = Trial.from_dict(row)
    assert again.as_dict()["billed_tokens_harvest"] == 239, "derived again from the audit"


def test_a_row_without_a_harvest_records_none() -> None:
    plain = Trial(task_id="tiny-task", arm="b", trial=1, status="ok")
    assert plain.as_dict()["billed_tokens_harvest"] is None
    unaudited = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    unaudited.usage_audit = {"audited": False, "source": "", "detail": "none"}
    assert unaudited.as_dict()["billed_tokens_harvest"] is None
    odd = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    odd.usage_audit = {"audited": True, "billed_tokens": "oops"}
    assert odd.as_dict()["billed_tokens_harvest"] is None


def test_the_dump_carries_it() -> None:
    trial = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    trial.usage_audit = ONLY_RESEARCHERS
    facts = flow_facts._trial_facts(json.loads(json.dumps(trial.as_dict())))
    assert facts["billed_tokens_harvest"] == 239
    assert flow_facts._trial_facts({"arm": "x"})["billed_tokens_harvest"] is None
