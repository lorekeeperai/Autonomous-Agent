"""A row read from a report against an exit-only baseline says it was compared with nothing.

When the baseline is still the exit pseudo-test alone after the gate asked for it again (the
recomputation read nothing more, was refused, or could not run), a row with per-test outcomes
stands beside one vanished pseudo-test and `0 regressions` - a comparison that compares nothing.
The row carries ``compared_with_nothing: true``, the summary ends ``; <k> compared with
nothing`` and the dump names the rows. No verdict changes; a row compared with tests carries none.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts, node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import RepoRun
from tests.harness.gate_rows_support import canned, exit_id, tap

RICH = {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}
ROW = tap("ok one", "not ok two")


def _gate(
    tmp_path: Path, run: RepoRun, baseline: dict[str, str], recomputed: dict[str, str] | None
) -> GateResult:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    pins: dict[str, Any] = {"alpha": object()}
    real_run = node_gate.run_repo
    node_gate.run_repo = lambda *a, **k: run  # type: ignore[assignment]
    try:
        return node_gate.run_node_gate(
            {"alpha": clone},
            pins,
            lambda name: dict(baseline),
            tmp_path / "gate",
            LOCAL_RUNTIME,
            tmp_path / "npm",
            baseline_recompute=lambda name, why: recomputed,
        )
    finally:
        node_gate.run_repo = real_run


def test_row_against_a_baseline_that_stays_exit_only_says_compared_with_nothing(
    tmp_path: Path,
) -> None:
    """The main behaviour, with ``tmp_path`` alone: the flag, the suffix and the dump."""
    for index, (baseline, again) in enumerate(
        (
            ({exit_id("alpha"): "pass"}, None),  # the cache refused: the current reader wrote it
            ({exit_id("alpha"): "pass"}, {exit_id("alpha"): "pass"}),  # recomputed, nothing more
            ({exit_id("alpha"): "fail"}, None),  # the baseline's run failed
        )
    ):
        g = _gate(tmp_path / str(index), canned(ROW, 1), baseline, again)
        row = g.by_service["alpha"]
        assert row["compared_with_nothing"] is True, index
        assert row["regressions"] == [] and row["failures"] == 1, "no verdict changes"
        assert g.summary.endswith("; 1 compared with nothing"), g.summary
        facts = flow_facts._gate_facts({"ran": True, "by_service": dict(g.by_service)})
        assert facts is not None and facts["compared_with_nothing"] == ["alpha"]
        assert len(facts["compared_with_nothing"]) == 1


def test_a_compared_row_carries_none(tmp_path: Path) -> None:
    # A baseline with tests; an exit-only baseline whose recomputation read the tests.
    for index, (baseline, again) in enumerate(((RICH, None), ({exit_id("alpha"): "pass"}, RICH))):
        g = _gate(tmp_path / str(index), canned(ROW, 1), baseline, again)
        row = g.by_service["alpha"]
        assert "compared_with_nothing" not in row
        assert row["regressions"] == ["alpha::tap::two"]
        assert "compared with nothing" not in g.summary
        facts = flow_facts._gate_facts({"ran": True, "by_service": dict(g.by_service)})
        assert facts is not None and facts["compared_with_nothing"] == []


def test_an_exit_only_row_is_not_a_row_read_from_a_report(tmp_path: Path) -> None:
    """Both sides on the pseudo-test: the pseudo-test is what is compared."""
    g = _gate(tmp_path, canned("ran something\n"), {exit_id("alpha"): "pass"}, None)
    assert "compared_with_nothing" not in g.by_service["alpha"]
    g = _gate(tmp_path / "failed", canned("boom\n", 1), {exit_id("alpha"): "fail"}, None)
    assert g.by_service["alpha"]["built"] == node_gate.BUILT_NOT_GATED
    assert "compared_with_nothing" not in g.by_service["alpha"]


def test_a_row_recorded_before_the_key_reads_as_none() -> None:
    facts = flow_facts._gate_facts({"ran": True, "by_service": {"alpha": {"built": "success"}}})
    assert facts is not None and facts["compared_with_nothing"] == []
