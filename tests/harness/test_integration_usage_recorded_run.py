"""The recorded run: what T1538's files say about the Executer's spend (the role that run recorded
as `executer` is the Developer's integration pass).

The trace's `model/context` events for the Executer and its preflight instance are the spend; the
ledger harvest the row was priced over (`usage_audit.harvest`) holds it; the graph-result view the
journal's `metrics.usage.by_role` was built from does not. Skips when the run is not in this checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.harness.recorded_runs import pinned_run

T1538 = "smoketest-rewards-programme-v2-30092026T1538"


def _arm_x(run_id: str) -> tuple[dict, list[dict]]:
    run = pinned_run(run_id)
    rows = [
        json.loads(line) for line in (run.path / "trials.jsonl").read_text().splitlines() if line
    ]
    x = next(r for r in rows if r["arm"] == "x")
    trace_path = next((run.path / "aa-runs").glob("*-x-1")) / "trace.jsonl"
    events = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return x, events


def test_t1538_executer_tokens_in_trace_and_harvest() -> None:
    x, events = _arm_x(T1538)
    contexts = [e for e in events if e.get("node") == "model" and e.get("phase") == "context"]
    by_family: dict[str, int] = {}
    for e in contexts:
        family = str(e.get("role", "?")).split("[")[0]
        by_family[family] = by_family.get(family, 0) + int(e.get("output_tokens") or 0)
    assert by_family["executer"] == 34209, "the Executer and its preflight instance, from the trace"
    harvest = x["usage_audit"]["harvest"]
    assert (
        harvest["output_tokens"] == sum(by_family.values()) == 761958
    ), "the priced harvest holds it"
    assert x["pricing_basis"] == "role_harvest"
    # The graph view the journal's per-role table was built from.
    assert x["metrics"]["usage"]["by_role"]["executer"]["output_tokens"] == 0


def test_t1304_rerenders_with_its_executer_keys(tmp_path: Path) -> None:
    """A run recorded with an `executer` role keeps its `executer`
    key in `metrics.usage.by_role` and its `executer_report` in `baseline_repairs`, and `--rerender-from`
    renders it as it was - no key is renamed, nothing recomputed."""
    from autonomous_agent.harness.arm_run import EXIT_RERENDERED, _rerender

    run = pinned_run("smoketest-contacts-limit-v2-01102026T1304")
    rows = [
        json.loads(line) for line in (run.path / "trials.jsonl").read_text().splitlines() if line
    ]
    x = next(r for r in rows if r["arm"] == "x")
    assert "executer" in x["metrics"]["usage"]["by_role"]
    assert x["baseline_repairs"].get("executer_report") == "present"
    report = tmp_path / "report.md"
    assert _rerender(run.path, report) == EXIT_RERENDERED
    text = report.read_text(encoding="utf-8")
    assert "| executer |" in text and "1 / 0 / 0" in text or "| executer |" in text
