"""A gate row read from another source than its baseline compares nothing.

A Node row parsed from one artifact (TAP on stdout) against a baseline parsed from another (a
JUnit file) shares no id with it. When the gate is told the baseline's source
(``baseline_source_for``) and it differs from the row's:

* the row is **re-read with the baseline's source** when that artifact exists in the run
  (``reread_from`` names the source it had), then compared as any row;
* else it is ``comparison: incomparable``: ``baseline_source`` named, the failing ids kept as
  ``failing_ids`` (capped), the closing lines as ``output_tail``, no ``vanished``, and the gate
  summary ends ``; <k> incomparable``.

A row and a baseline of one source, a baseline whose source nobody knows and the exit-code rows
(``unmeasured``, ``not gated``, ``unreadable``) are compared as usual.

Hermetic.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, flow_facts, node_gate
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import (
    COMPARISON_INCOMPARABLE,
    FAILING_IDS_CAP,
    RepoRun,
    RunPlan,
)
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap
from tests.harness.node_gate_polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
    polyrepo,
)

ROOT = Path(__file__).resolve().parents[2]

JUNIT = (
    '<testsuites><testsuite name="unit">'
    '<testcase classname="unit" name="one"/>'
    '<testcase classname="unit" name="two"><failure>boom</failure></testcase>'
    "</testsuite></testsuites>"
)


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stdout: str,
    baseline: Mapping[str, str],
    baseline_source: str | None,
    junit: str | None = None,
    exit_code: int = 0,
) -> GateResult:
    """The gate over one synthetic clone ``alpha``: a canned run (optionally leaving a JUnit file),
    a baseline as a dict and the source that baseline was read from."""
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )

    def fake_run(
        repo_dir: Path, plan: RunPlan, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        if junit is not None:
            report = repo_dir / "test" / "results" / "junit.xml"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(junit, encoding="utf-8")
            later = time.time() + 5
            os.utime(report, (later, later))
        return RepoRun(
            exit_code=exit_code,
            stdout=stdout,
            elapsed_s=1.0,
            installed=True,
            timed_out=False,
            install_how="ci",
        )

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    pins: dict[str, Any] = {"alpha": object()}
    return node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(baseline),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
        baseline_source_for=lambda name: baseline_source,
    )


JUNIT_BASELINE = {"alpha::unit::one": "pass", "alpha::unit::two": "pass"}
TAP_BASELINE = {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}


def test_a_row_without_the_baselines_artifact_is_incomparable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=tap("ok one", "not ok two"),
        baseline=JUNIT_BASELINE,
        baseline_source="junit",
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert row["source"] == "tap"
    assert row["comparison"] == COMPARISON_INCOMPARABLE == "incomparable"
    assert row["baseline_source"] == "junit"
    assert row["failing_ids"] == ["alpha::tap::two"], "the failing ids are kept"
    assert (row["tests"], row["failures"]) == (2, 1)
    assert row["regressions"] == [] and row["newly_passing"] == []
    assert "vanished" not in row and "vanished_ids" not in row, "nothing was compared"
    assert "not ok 2 - two" in row["output_tail"]
    assert g.summary.endswith("; 1 incomparable")
    assert g.regressions == []


def test_a_passing_incomparable_row_keeps_a_tail_and_no_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=tap("ok one", "ok two"),
        baseline=JUNIT_BASELINE,
        baseline_source="junit",
    )
    row = g.by_service["alpha"]
    assert row["comparison"] == "incomparable" and row["failing_ids"] == []
    assert "ok 2 - two" in row["output_tail"]
    assert "; 1 incomparable" in g.summary


def test_the_failing_ids_are_capped_and_the_count_is_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = [f"not ok t{i:03d}" for i in range(FAILING_IDS_CAP + 7)]
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=tap(*lines),
        baseline=JUNIT_BASELINE,
        baseline_source="junit",
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert row["failures"] == FAILING_IDS_CAP + 7
    assert len(row["failing_ids"]) == FAILING_IDS_CAP
    assert row["failing_ids"][0] == "alpha::tap::t000"


def test_a_row_is_reread_with_the_baselines_source_when_its_artifact_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The run left a JUnit file (read first) and printed TAP; the baseline was read from TAP.
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=tap("ok one", "not ok two", "ok three"),
        junit=JUNIT,
        baseline=TAP_BASELINE,
        baseline_source="tap",
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert row["source"] == "tap" and row["reread_from"] == "junit"
    assert "comparison" not in row and "baseline_source" not in row
    assert (row["tests"], row["failures"]) == (3, 1)
    assert row["regressions"] == ["alpha::tap::two"], "ids of one source compare"
    assert "vanished" not in row
    assert "incomparable" not in g.summary
    assert g.regressions == ["alpha::tap::two"]


def test_a_summary_row_against_ids_it_cannot_reread_is_incomparable_not_count_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout="\n  3 passing (1s)\n  1 failing\n",
        baseline={"alpha::a.test.js::one": "pass", "alpha::a.test.js::two": "pass"},
        baseline_source="jest_json",
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert row["source"] == "summary"
    assert row["comparison"] == "incomparable" and row["baseline_source"] == "jest_json"
    assert row["regressions"] == []
    assert len(row["failing_ids"]) == 1


def test_a_row_is_reread_as_a_summary_when_the_baseline_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout="\n  1 passing (1s)\n  1 failing\n",
        junit=JUNIT,
        baseline={"alpha::summary::passed 1": "pass", "alpha::summary::passed 2": "pass"},
        baseline_source="summary",
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert row["source"] == "summary" and row["reread_from"] == "junit"
    assert len(row["regressions"]) == 1, "one failing against none at the baseline"


def test_one_source_on_both_sides_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=tap("ok one", "not ok two"),
        baseline={**TAP_BASELINE, "alpha::tap::gone": "pass"},
        baseline_source="tap",
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert row["regressions"] == ["alpha::tap::two"] and row["vanished"] == 1
    for key in ("comparison", "baseline_source", "reread_from", "output_tail"):
        assert key not in row, key
    # Every failing row names its failing ids, comparable or not.
    assert row["failing_ids"] == ["alpha::tap::two"]
    assert "incomparable" not in g.summary


def test_a_baseline_of_unknown_source_is_compared_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=tap("ok one", "not ok two"),
        baseline=JUNIT_BASELINE,
        baseline_source=None,
        exit_code=1,
    )
    row = g.by_service["alpha"]
    assert "comparison" not in row and row["vanished"] == 2


@pytest.mark.parametrize(
    ("stdout", "exit_code", "baseline", "baseline_source", "expected"),
    [
        # the run left nothing to read: the exit-code rules stay
        ("boom\n", 1, JUNIT_BASELINE, "junit", {"unreadable": True, "unmeasured": True}),
        ("fine\n", 0, JUNIT_BASELINE, "junit", {"unmeasured": True}),
        # the baseline left nothing to read
        (tap("ok one"), 0, {exit_id("alpha"): "fail"}, "exit_code", {"baseline_exit_only": True}),
    ],
)
def test_the_exit_code_rows_keep_their_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    exit_code: int,
    baseline: Mapping[str, str],
    baseline_source: str,
    expected: Mapping[str, Any],
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        stdout=stdout,
        baseline=baseline,
        baseline_source=baseline_source,
        exit_code=exit_code,
    )
    row = g.by_service["alpha"]
    assert "comparison" not in row and "incomparable" not in g.summary
    for key, value in expected.items():
        assert row[key] == value, key


def test_the_gate_without_a_source_lookup_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(tap("ok one", "not ok two"), exit_code=1)},
        {"alpha": JUNIT_BASELINE},
    )
    assert "comparison" not in g.by_service["alpha"]


# --- the harness and the dump ---------------------------------------------------------------------


def test_the_harness_tells_the_gate_each_baselines_source(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    gate = Gate(
        enabled=True,
        runtime="docker",
        toolchain="node",
        npm=polyrepo.cache / ".npm",
        pins={p.name: p for p in polyrepo.corpus.members},
        timeout_s=60,
    )
    computed, cached = sorted(gate.pins)[:2]
    told: dict[str, str | None] = {}

    def fake_baseline(root: Path, member: Any, *args: Any, **kwargs: Any) -> dict[str, str]:
        if member.name == computed:
            kwargs["progress"](
                member.name,
                "baseline_end",
                {"tests": 1, "failing": 0, "source": "junit", "elapsed_s": 2.0},
            )
            return {f"{computed}::s::a": "pass"}
        return {f"{cached}::summary::passed 1": "pass"}

    def fake_run_node_gate(
        repos: Any, pins: Any, baseline_for: Any, *args: Any, **kwargs: Any
    ) -> GateResult:
        lookup = kwargs["baseline_source_for"]
        told["never asked"] = lookup("never asked")
        for name in sorted(repos):
            baseline_for(name)
            told[name] = lookup(name)
        return GateResult(ran=True, compiled=True, summary="2 repositories")

    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", fake_baseline)
    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    repos = {name: tmp_path / "wt" / name for name in (computed, cached)}
    abx_harness._apply_node_gate(trial, repos, _task(), gate, run_dir, "x", 1)
    assert "gate_error" not in trial.score.detail, trial.score.detail.get("gate_error")
    assert told == {"never asked": None, computed: "junit", cached: "summary"}


def test_the_dump_names_incomparable_rows_and_lists_them_as_failed_rows() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "alpha": {
                "built": "success",
                "source": "tap",
                "comparison": "incomparable",
                "baseline_source": "junit",
                "failing_ids": ["alpha::tap::two"],
                "output_tail": "not ok 2 - two",
            },
            "beta": {"built": "success", "source": "tap", "comparison": "count-only"},
        },
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None and facts["incomparable"] == ["alpha"]
    assert facts["failed_rows"] == [
        {
            "service": "alpha",
            "built": "success",
            "source": "tap",
            "comparison": "incomparable",
            "baseline_source": "junit",
            "failing_ids": ["alpha::tap::two"],
            "output_tail": "not ok 2 - two",
        }
    ]
    before = flow_facts._gate_facts({"ran": True, "by_service": {}})
    assert before is not None and before["incomparable"] == []
