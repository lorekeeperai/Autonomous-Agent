"""Each Node baseline's counts are a record, not only a stderr line.

The Node gate takes one baseline per touched repository:

* ``baseline_outcomes_node`` reports ``failing`` and ``source`` with ``baseline_end`` and keeps the
  ``source`` in the baseline's ``.install`` sidecar, so a cached baseline still names it;
* ``_apply_node_gate`` writes ``baselines: {<repo>: {tests, failing, source, elapsed_s, cached,
  prewarmed}}`` into the trial row's gate detail, and the ``gate.<arm>`` end event carries it;
* ``flow_facts`` fills ``baseline_tests_by_repository`` from the row and drops the
  ``not_applicable`` entry when a row holds the record (a run recorded without it keeps the entry).

Hermetic: no docker, no npm; git on tiny repositories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, flow_facts, node_gate
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.maven import LOCAL_RUNTIME, BaselineUnusable, GateResult
from autonomous_agent.harness.node_gate import (
    RepoRun,
    baseline_install_path,
    baseline_outcomes_node,
    baseline_record,
    baseline_source,
)
from tests.harness.node_gate_polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
    polyrepo,
)
from tests.harness.test_node_gate_gate import _corpus_repo

TAP = "TAP version 13\nok 1 - one\nnot ok 2 - two\nok 3 - three\n1..3\n"


def _run(stdout: str, exit_code: int = 0) -> Any:
    def fake_run(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        return RepoRun(
            exit_code=exit_code, stdout=stdout, elapsed_s=0.1, installed=True, timed_out=False
        )

    return fake_run


# --- the pure record ------------------------------------------------------------------------------


def test_a_record_counts_tests_and_failing_and_names_the_source() -> None:
    found = {"alpha::tap::one": "pass", "alpha::tap::two": "fail"}
    record = baseline_record(
        "alpha", found, source="tap", elapsed_s=12.3456, cached=False, prewarmed=True
    )
    assert record == {
        "tests": 2,
        "failing": 1,
        "source": "tap",
        "elapsed_s": 12.346,
        "cached": False,
        "prewarmed": True,
    }


def test_a_record_reads_the_source_off_the_ids_when_nothing_names_it() -> None:
    summary = node_gate.summary_outcomes(3, 1)
    summary = {f"alpha::{key}": outcome for key, outcome in summary.items()}
    record = baseline_record("alpha", summary, source=None, elapsed_s=0.0, cached=True)
    assert (record["tests"], record["failing"], record["source"]) == (4, 1, "summary")
    assert record["cached"] is True and record["prewarmed"] is False
    # The exit code is an outcome of the run, not a test: 0 tests, 0 failing.
    exit_only = {"alpha::test::exit": "fail"}
    record = baseline_record("alpha", exit_only, source=None, elapsed_s=0.0, cached=True)
    assert (record["tests"], record["failing"], record["source"]) == (0, 0, "exit_code")
    unknown = baseline_record(
        "alpha", {"alpha::s::t": "pass"}, source=None, elapsed_s=0, cached=True
    )
    assert unknown["source"] is None
    assert baseline_record("alpha", {}, source=None, elapsed_s=0, cached=True)["source"] == "none"


# --- what the computation reports and keeps -------------------------------------------------------


def test_a_computation_reports_failing_and_source_and_the_sidecar_keeps_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    monkeypatch.setattr(node_gate, "run_repo", _run(TAP, exit_code=1))
    events: list[tuple[str, str, dict[str, Any]]] = []
    cache = tmp_path / "cache"
    baseline_outcomes_node(
        tmp_path / "corpus",
        member,
        cache,
        LOCAL_RUNTIME,
        tmp_path / "npm",
        progress=lambda repo, phase, fields: events.append((repo, phase, dict(fields))),
    )
    (end,) = [fields for _, phase, fields in events if phase == "baseline_end"]
    assert (end["tests"], end["failing"], end["source"]) == (3, 1, "tap")
    sidecar = json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8"))
    assert sidecar["source"] == "tap" and "install" in sidecar
    assert baseline_source(cache, member) == "tap"


def test_a_sidecar_without_a_source_or_no_sidecar_names_none(tmp_path: Path) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    assert baseline_source(cache, member) is None
    baseline_install_path(cache, member).write_text('{"install": "ci"}', encoding="utf-8")
    assert baseline_source(cache, member) is None
    baseline_install_path(cache, member).write_text("not json", encoding="utf-8")
    assert baseline_source(cache, member) is None


# --- the trial row --------------------------------------------------------------------------------


def _node_gate(polyrepo: Polyrepo) -> Gate:  # noqa: F811
    return Gate(
        enabled=True,
        runtime="docker",
        toolchain="node",
        npm=polyrepo.cache / ".npm",
        pins={p.name: p for p in polyrepo.corpus.members},
        timeout_s=60,
    )


def test_the_gate_row_records_each_baseline_computed_cached_or_unusable(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    gate = _node_gate(polyrepo)
    names = sorted(gate.pins)
    computed, cached, broken = names[0], names[1], names[2]

    def fake_baseline(root: Path, member: Any, *args: Any, **kwargs: Any) -> dict[str, str]:
        progress = kwargs["progress"]
        if member.name == computed:
            progress(member.name, "baseline_start", {})
            progress(
                member.name,
                "baseline_end",
                {"tests": 2, "failing": 1, "source": "junit", "elapsed_s": 41.5, "install": "ci"},
            )
            return {f"{computed}::s::a": "pass", f"{computed}::s::b": "fail"}
        if member.name == cached:
            return {f"{cached}::summary::passed 1": "pass"}
        raise BaselineUnusable("the baseline install failed\nmore lines")

    def fake_run_node_gate(
        repos: Any, pins: Any, baseline_for: Any, *args: Any, **kwargs: Any
    ) -> GateResult:
        for name in sorted(repos):
            try:
                baseline_for(name)
            except BaselineUnusable:
                pass
        return GateResult(ran=True, compiled=True, summary="3 repositories")

    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", fake_baseline)
    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    repos = {name: tmp_path / "wt" / name for name in (computed, cached, broken)}
    abx_harness._apply_node_gate(trial, repos, _task(), gate, run_dir, "x", 1)
    assert "gate_error" not in trial.score.detail, trial.score.detail.get("gate_error")
    baselines = trial.score.detail["gate"]["baselines"]
    assert baselines[computed] == {
        "tests": 2,
        "failing": 1,
        "source": "junit",
        "elapsed_s": 41.5,
        "cached": False,
        "prewarmed": False,
    }
    assert baselines[cached] == {
        "tests": 1,
        "failing": 0,
        "source": "summary",
        "elapsed_s": 0.0,
        "cached": True,
        "prewarmed": False,
    }
    assert baselines[broken]["error"] == "the baseline install failed"
    assert baselines[broken]["tests"] is None and baselines[broken]["cached"] is False


# --- the activity event ---------------------------------------------------------------------------


def _gate_end_event(tmp_path: Path, trial: Trial, arm: str) -> dict[str, Any]:
    abx_benchmark._record_trial_activity(
        tmp_path,
        arm,
        trial,
        started="2026-11-10T10:00:00.000000+00:00",
        returned="2026-11-10T10:30:00.000000+00:00",
        gate=Gate(enabled=True),
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "harness-activity.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return next(e for e in events if e["step"] == f"gate.{arm}" and e["phase"] == "end")


def test_the_gate_activity_event_carries_the_baselines(tmp_path: Path) -> None:
    record = {"alpha": {"tests": 2, "failing": 1, "source": "junit", "elapsed_s": 41.5}}
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    trial.score.detail["gate"] = {"ran": True, "wait_s": 0.0, "width": 1, "baselines": record}
    end = _gate_end_event(tmp_path, trial, "x")
    assert json.loads(end["data"]["baselines"]) == record
    older = Trial(task_id=TASK_ID, arm="a", trial=1, status="ok", layout="multirepo")
    older.score.detail["gate"] = {"ran": True, "wait_s": 0.0, "width": 1}
    assert "baselines" not in _gate_end_event(tmp_path, older, "a")["data"]


# --- the dump -------------------------------------------------------------------------------------


def test_the_dump_fills_the_counts_and_drops_the_note_only_with_the_record() -> None:
    record = {"alpha": {"tests": 2, "failing": 1, "source": "junit"}}
    facts = flow_facts._gate_facts({"ran": True, "by_service": {}, "baselines": record})
    assert facts is not None and facts["baseline_tests_by_repository"] == record
    older = flow_facts._gate_facts({"ran": True, "by_service": {}})
    assert older is not None and older["baseline_tests_by_repository"] is None

    def note() -> dict[str, str]:
        return {flow_facts.BASELINE_COUNTS_FIELD: flow_facts.BASELINE_COUNTS_REASON, "other": "x"}

    with_record = {"a": {"gate": facts}, "b": {"gate": None}}
    assert flow_facts._without_filled_baseline_note(note(), with_record) == {"other": "x"}
    without = {"a": {"gate": older}}
    assert flow_facts._without_filled_baseline_note(note(), without) == note()
    assert flow_facts._without_filled_baseline_note(note(), None) == note()
