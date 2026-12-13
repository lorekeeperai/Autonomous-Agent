"""The single-tree baseline keeps the module of every test id and each module's build status.

The baseline is a flat ``{id: outcome}`` map: no module per id, no build status per module. A
baseline computation writes a record beside the map - ``baseline-<key>.modules`` - with
``modules`` (``built``, ``report``) and ``tests`` (id -> module); the map file keeps its shape. A
cached baseline without the record is NOT recomputed, and the gate falls back to walking the arm's
tree (which cannot attribute a class the arm moved or deleted). With the record:
``vanished_not_compiled`` is counted from the baseline's own module map, each not-compiled row
says ``baseline_built``, and the summary reads ``; <k> of <n> modules did not compile (<j> of them
at the baseline too)``.

Hermetic: Maven is replaced; no baseline is computed.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, flow_facts, maven
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.arm_run import EXIT_OK, exit_code_for
from autonomous_agent.harness.maven import GateResult, run_gate
from tests.harness.test_aa862_gate_says_modules_did_not_compile import (
    _STDOUT,
    BASELINE,
    MODULES,
    _Proc,
    _test_class,
)
from tests.harness.test_maven import _POM_WITH_NAME, _write_pom, _write_reports

#: What a computed baseline records: ``svc-b`` and ``svc-c`` ran tests, ``svc-d`` did not
#: compile at the baseline either, and the removed class ran in ``svc-b``.
RECORD: dict[str, Any] = {
    "version": 1,
    "modules": {
        "svc-a": {"built": "success", "report": True},
        "svc-b": {"built": "success", "report": True},
        "svc-c": {"built": "failure", "report": True},
        "svc-d": {"built": "failure", "report": False},
    },
    "tests": {
        "C#kept": "svc-a",
        "pkg.b.BrokenTest#keeps": "svc-b",
        "pkg.b.BrokenTest#holds": "svc-b",
        "pkg.b.BrokenTest$Inner#nested": "svc-b",
        "pkg.b.BrokenTest#was_red": "svc-b",
        "gone.RemovedTest#deleted": "svc-b",
        "pkg.c.OtherTest#stays": "svc-c",
    },
}


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    record: dict[str, Any] | None,
    stdout: str = _STDOUT,
    modules: tuple[str, ...] = MODULES,
    classes: bool = False,
) -> GateResult:
    """``svc-a`` runs one passing test, the others fail in the reactor without a report. The
    tree holds no test class unless ``classes``: the arm's tree is of no use to the count."""
    for module in modules:
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    if classes:
        _test_class(tmp_path, "svc-b", "pkg.b.BrokenTest")

    def _run(worktree: Path, asked: tuple[str, ...], *a: object, **k: object) -> _Proc:
        _write_reports(worktree, "svc-a", {"kept": "pass"})
        return _Proc(stdout)

    monkeypatch.setattr(maven, "_mvn", _run)
    return run_gate(
        tmp_path, modules, tmp_path / "m2", 60, dict(BASELINE), "/rt", baseline_modules=record
    )


def test_a_baseline_with_its_module_record_counts_without_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(tmp_path, monkeypatch, record=RECORD)
    assert g.not_compiled == ["svc-b", "svc-c", "svc-d"]
    rows = g.by_service
    # The class the arm's tree no longer holds is attributed too: 5 ids, 4 of them passing.
    assert (rows["svc-b"]["baseline_tests"], rows["svc-b"]["vanished_not_compiled"]) == (5, 4)
    assert (rows["svc-c"]["baseline_tests"], rows["svc-c"]["vanished_not_compiled"]) == (1, 1)
    assert (rows["svc-d"]["baseline_tests"], rows["svc-d"]["vanished_not_compiled"]) == (0, 0)
    assert [rows[m]["baseline_built"] for m in ("svc-b", "svc-c", "svc-d")] == [
        "success",
        "failure",
        "failure",
    ]
    assert [rows[m]["baseline_report"] for m in ("svc-b", "svc-c", "svc-d")] == [True, True, False]
    assert "baseline_built" not in rows["svc-a"]
    assert g.vanished_not_compiled == 5
    assert "gone.RemovedTest#deleted" in g.vanished_not_compiled_ids
    assert g.not_compiled_at_baseline == 1
    assert g.regressions == [], "never added to the regressions"
    assert g.compiled is False and g.compiled_all is False
    assert g.summary == (
        "1 tests; 0 failing (baseline 1); 0 regressions, 0 newly passing; "
        "3 of 4 modules did not compile (1 of them at the baseline too); "
        "5 baseline-passing tests not run there"
    )
    record = g.as_dict()
    assert record["not_compiled_at_baseline"] == 1 and record["vanished_not_compiled"] == 5


def test_a_module_broken_at_the_baseline_too_is_said_so_and_does_not_flip_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = _STDOUT.replace("svc-b 1.0 ......................................... FAILURE", "x")
    stdout = stdout.replace("svc-c 1.0 ......................................... FAILURE", "y")
    g = _gate(tmp_path, monkeypatch, record=RECORD, stdout=stdout, modules=("svc-a", "svc-d"))
    assert g.not_compiled == ["svc-d"] and g.not_compiled_at_baseline == 1
    assert g.compiled is True and g.no_regressions is True, "AA-862's rule, unchanged"
    assert g.summary.endswith(
        "0 regressions, 0 newly passing; 1 of 2 modules did not compile "
        "(1 of them at the baseline too)"
    )
    # A module the record does not hold was not at the baseline.
    partial = {**RECORD, "modules": {"svc-a": RECORD["modules"]["svc-a"]}}
    g = _gate(
        tmp_path / "p", monkeypatch, record=partial, stdout=stdout, modules=("svc-a", "svc-d")
    )
    assert g.by_service["svc-d"]["baseline_built"] == "absent"
    assert g.not_compiled_at_baseline == 0
    assert g.summary.endswith("1 of 2 modules did not compile (0 of them at the baseline too)")


def test_an_older_baseline_without_the_record_reads_exactly_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(tmp_path, monkeypatch, record=None, classes=True)
    # The tree walk: only the class the tree holds is placed.
    assert g.vanished_not_compiled == 3
    assert g.by_service["svc-b"]["baseline_tests"] == 4
    assert not any("baseline_built" in row for row in g.by_service.values())
    assert g.not_compiled_at_baseline is None
    assert g.summary == (
        "1 tests; 0 failing (baseline 1); 0 regressions, 0 newly passing; "
        "3 of 4 modules did not compile; 3 baseline-passing tests not run there"
    )
    assert "not_compiled_at_baseline" not in g.as_dict()


def _baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> dict[str, str]:
    def fake_make_worktree(root: Path, dest: Path, sha: str, *, overlay: Any = None) -> Path:
        for module in ("svc-a", "svc-b", "svc-c"):
            _write_pom(dest, module, _POM_WITH_NAME.format(artifact=module, name=module))
        return dest

    def _run(worktree: Path, asked: tuple[str, ...], *a: object, **k: object) -> _Proc:
        calls.append("mvn")
        _write_reports(worktree, "svc-a", {"kept": "pass", "red": "fail"})
        _write_reports(worktree, "svc-c", {"other": "pass"})
        return _Proc(
            "[INFO] Reactor Summary:\n[INFO] \n"
            "[INFO] svc-a 1.0 ......................................... FAILURE [  2.000 s]\n"
            "[INFO] svc-b 1.0 ......................................... SKIPPED\n"
            "[INFO] BUILD FAILURE\n"
        )

    monkeypatch.setattr("autonomous_agent.harness.corpus.make_worktree", fake_make_worktree)
    monkeypatch.setattr("autonomous_agent.harness.corpus.remove_worktree", lambda root, dest: None)
    monkeypatch.setattr(maven, "_mvn", _run)
    return maven.baseline_outcomes(
        tmp_path, "abc1234", ("svc-a", "svc-b"), tmp_path / "m2", tmp_path / "cache", "/rt"
    )


def test_a_baseline_computed_now_writes_the_record_beside_an_unchanged_id_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    outcomes = _baseline(tmp_path, monkeypatch, calls)
    key = maven.baseline_key("abc1234", ("svc-a", "svc-b"))
    cache = tmp_path / "cache"
    # The id map: the same file, the same shape - ids to outcomes and nothing else.
    assert outcomes == {"C#kept": "pass", "C#red": "fail", "C#other": "pass"}
    assert json.loads((cache / f"baseline-{key}.json").read_text()) == outcomes
    assert maven.baseline_modules_path(cache, key).name == f"baseline-{key}.modules"
    assert [p.name for p in cache.glob("baseline-*.json")] == [f"baseline-{key}.json"]
    record = maven.baseline_modules(cache, "abc1234", ("svc-a", "svc-b"))
    assert record == {
        "version": 1,
        "modules": {
            "svc-a": {"built": "failure", "report": True},
            "svc-b": {"built": "skipped", "report": False},
            "svc-c": {"built": "unknown", "report": True},
        },
        # An id two modules report belongs to the one whose outcome the flat map keeps.
        "tests": {"C#kept": "svc-a", "C#red": "svc-a", "C#other": "svc-c"},
    }
    # The second call reads the cache: no build, the same answer.
    assert _baseline(tmp_path, monkeypatch, calls) == outcomes and calls == ["mvn"]


def test_a_baseline_cached_before_the_record_is_not_recomputed_and_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = maven.baseline_key("abc1234", ("svc-a", "svc-b"))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"baseline-{key}.json").write_text(json.dumps({"C#old": "pass"}), encoding="utf-8")
    calls: list[str] = []
    assert _baseline(tmp_path, monkeypatch, calls) == {"C#old": "pass"}
    assert calls == [], "recomputing costs minutes per run: an older baseline is read as it is"
    assert not maven.baseline_modules_path(cache, key).exists()
    assert maven.baseline_modules(cache, "abc1234", ("svc-a", "svc-b")) is None
    # A record that does not parse, or is not that shape, reads as none.
    for text in ("{not json", "[]", json.dumps({"modules": [], "tests": {}})):
        maven.baseline_modules_path(cache, key).write_text(text, encoding="utf-8")
        assert maven.baseline_modules(cache, "abc1234", ("svc-a", "svc-b")) is None


def test_the_harness_hands_the_record_to_the_gate() -> None:
    assert Gate(enabled=True).baseline_modules is None
    assert "baseline_modules=gate.baseline_modules" in inspect.getsource(abx_harness)
    for module in (abx_harness, abx_benchmark):
        assert "gate.baseline_modules = baseline_modules(" in inspect.getsource(module)


def test_the_record_changes_no_status_and_no_exit_code_and_the_dump_says_it() -> None:
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.compiled = True
    gate = {
        "ran": True,
        "compiled": True,
        "regressions": [],
        "not_compiled": ["svc-d"],
        "not_compiled_at_baseline": 1,
        "by_service": {},
    }
    trial.score.detail["gate"] = gate
    assert trial.status == "ok" and exit_code_for(("a",), {"a": [trial]}, {}) == EXIT_OK
    facts = flow_facts._gate_facts(gate)
    assert facts is not None and facts["not_compiled_at_baseline"] == 1
    older = flow_facts._gate_facts({"ran": True, "compiled": True, "by_service": {}})
    assert older is not None
    assert older["not_compiled_at_baseline"] == {"not_applicable": flow_facts.NO_BASELINE_MODULES}
