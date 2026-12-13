"""A run that exits non-zero with every test passing is named.

A gate row may read ``built: failure``, n tests, 0 failing, ``failure_class: other``, its tail
ending ``n tests passed`` / ``k uncaught exceptions``. The baseline keeps outcomes, so the exit
status is recorded beside them:

* the baseline's ``.install`` sidecar keeps the exit status of its run (``exit_code``); a sidecar
  without the key reads unknown (``baseline_exit_code`` is ``None``);
* such a row carries ``exit_nonzero: true`` and ``baseline_exit_nonzero: true | false | null``;
* the gate summary ends ``; <k> exit non-zero``;
* ``failure_class`` names ``uncaught_exception`` and ``missing_file``.

No verdict changes: ``compiled`` and the regressions are unaffected.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, flow_facts, node_gate
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import (
    FAILURE_CLASSES,
    RepoRun,
    baseline_exit_code,
    baseline_install_path,
    baseline_outcomes_node,
    baseline_source,
    classify_failure,
    fill_baseline_exit,
)
from tests.harness.gate_rows_support import canned, tap
from tests.harness.node_gate_polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
    polyrepo,
)
from tests.harness.test_node_gate_gate import _corpus_repo

UNCAUGHT = "  ✔ lib › index › answers\n  ─\n\n  2 tests passed\n  5 uncaught exceptions\n"


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs: dict[str, RepoRun],
    baselines: dict[str, dict[str, str]],
) -> GateResult:
    repos: dict[str, Path] = {}
    for name in runs:
        clone = tmp_path / "arm" / name
        clone.mkdir(parents=True)
        (clone / "package.json").write_text(
            json.dumps({"name": name, "scripts": {"test": "runner test/*.js"}}), encoding="utf-8"
        )
        repos[name] = clone
    monkeypatch.setattr(node_gate, "run_repo", lambda repo_dir, *a, **k: runs[repo_dir.name])
    pins: dict[str, Any] = {name: object() for name in runs}
    return node_gate.run_node_gate(
        repos,
        pins,
        lambda name: dict(baselines[name]),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )


# --- the class ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        (UNCAUGHT, "uncaught_exception"),
        ("  1 unhandled rejection\n", "uncaught_exception"),
        (
            "[UnhandledPromiseRejection: This error originated either by throwing\n",
            "uncaught_exception",
        ),
        (
            "Error: ENOENT: no such file or directory, open '/ws/config/rules.json'\n",
            "missing_file",
        ),
        ("Error: Cannot find module './lib/absent'\n", "missing_file"),
        ("code: 'ERR_MODULE_NOT_FOUND'\n", "missing_file"),
        # The cause wins over its symptom: the missing file is what the exception was about.
        (
            "ENOENT: no such file or directory, open 'x.json'\n  5 uncaught exceptions\n",
            "missing_file",
        ),
        ("getaddrinfo ENOTFOUND host.invalid\n  1 uncaught exception\n", "network"),
        ("  3 tests failed\n", "other"),
    ],
)
def test_uncaught_exceptions_and_missing_files_have_a_class(tail: str, expected: str) -> None:
    assert classify_failure(tail) == expected
    assert expected in FAILURE_CLASSES


def test_the_classes_in_order() -> None:
    assert FAILURE_CLASSES == (
        "no_space",
        "unavailable",
        "network",
        "native_build",
        "compile",
        "missing_file",
        "uncaught_exception",
        "other",
    )


# --- the sidecar ----------------------------------------------------------------------------------


def _fake_run(stdout: str, exit_code: int) -> Any:
    def fake(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        return RepoRun(
            exit_code=exit_code, stdout=stdout, elapsed_s=0.1, installed=True, timed_out=False
        )

    return fake


@pytest.mark.parametrize("exit_code", [0, 1])
def test_the_sidecar_keeps_the_baseline_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(tap("ok one", "ok two"), exit_code))
    cache = tmp_path / "cache"
    events: list[dict[str, Any]] = []
    found = baseline_outcomes_node(
        tmp_path / "corpus",
        member,
        cache,
        LOCAL_RUNTIME,
        tmp_path / "npm",
        progress=lambda repo, phase, fields: events.append({"phase": phase, **fields}),
    )
    assert set(found.values()) == {"pass"}, "the outcomes file keeps its flat shape"
    sidecar = json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8"))
    assert sidecar["exit_code"] == exit_code
    assert baseline_exit_code(cache, member) == exit_code
    assert baseline_source(cache, member) == "tap", "the keys before it stay"
    (end,) = [e for e in events if e["phase"] == "baseline_end"]
    assert end["exit_code"] == exit_code


def test_a_sidecar_without_the_key_reads_unknown(tmp_path: Path) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    assert baseline_exit_code(cache, member) is None
    path = baseline_install_path(cache, member)
    path.write_text('{"install": "ci", "source": "tap"}', encoding="utf-8")
    assert baseline_exit_code(cache, member) is None
    path.write_text('{"install": "ci", "exit_code": true}', encoding="utf-8")
    assert baseline_exit_code(cache, member) is None, "a boolean is not an exit status"
    path.write_text("not json", encoding="utf-8")
    assert baseline_exit_code(cache, member) is None


def test_the_baseline_version_did_not_move() -> None:
    assert node_gate.NODE_BASELINE_VERSION == 4


# --- the row and the summary ----------------------------------------------------------------------


def test_a_green_run_that_exits_non_zero_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = {
        "quiet": canned(tap("ok one", "ok two") + UNCAUGHT, exit_code=1),
        "red": canned(tap("ok one", "not ok two"), exit_code=1),
        "green": canned(tap("ok one")),
    }
    baselines = {
        "quiet": {"quiet::tap::one": "pass", "quiet::tap::two": "pass"},
        "red": {"red::tap::one": "pass", "red::tap::two": "fail"},
        "green": {"green::tap::one": "pass"},
    }
    g = _gate(tmp_path, monkeypatch, runs, baselines)
    quiet = g.by_service["quiet"]
    assert quiet["exit_nonzero"] is True
    assert quiet["baseline_exit_nonzero"] is None, "the gate holds outcomes only"
    assert quiet["failure_class"] == "uncaught_exception"
    for name in ("red", "green"):
        assert "exit_nonzero" not in g.by_service[name], name
        assert "baseline_exit_nonzero" not in g.by_service[name], name
    # No verdict change.
    assert (quiet["built"], quiet["compiled"], quiet["failures"]) == ("failure", True, 0)
    assert g.compiled is True and g.regressions == []
    assert g.summary == "3 repositories; 5 tests; 1 failing; 0 regressions; 1 exit non-zero"


def test_an_unread_or_timed_out_run_is_not_such_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        {
            "silent": canned("boom\n", exit_code=1),
            "slow": canned(tap("ok one"), exit_code=None, timed_out=True),
        },
        {"silent": {"silent::tap::one": "pass"}, "slow": {"slow::tap::one": "pass"}},
    )
    assert "exit_nonzero" not in g.by_service["silent"], "the exit code is its only outcome"
    assert "exit_nonzero" not in g.by_service["slow"]
    assert "exit non-zero" not in g.summary


# --- the baseline's side --------------------------------------------------------------------------


def test_the_baseline_side_is_filled_from_the_sidecar(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    pins = {name: _corpus_repo(corpus, name) for name in ("before", "new", "old")}
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, text in (
        ("before", '{"install": "ci", "source": "tap", "exit_code": 1}'),
        ("new", '{"install": "ci", "source": "tap", "exit_code": 0}'),
        ("old", '{"install": "ci", "source": "tap"}'),
    ):
        baseline_install_path(cache, pins[name]).write_text(text, encoding="utf-8")
    rows: dict[str, Any] = {
        name: {"exit_nonzero": True, "baseline_exit_nonzero": None}
        for name in ("before", "new", "old", "unpinned")
    }
    rows["before/pkg"] = {"exit_nonzero": True, "baseline_exit_nonzero": None, "added": True}
    rows["plain"] = {"built": "success"}
    fill_baseline_exit(rows, cache, pins)
    assert rows["before"]["baseline_exit_nonzero"] is True
    assert rows["new"]["baseline_exit_nonzero"] is False
    assert rows["old"]["baseline_exit_nonzero"] is None, "a sidecar from before the key"
    assert rows["unpinned"]["baseline_exit_nonzero"] is None
    assert rows["before/pkg"]["baseline_exit_nonzero"] is None, "an added package has no baseline"
    assert rows["plain"] == {"built": "success"}


def test_the_harness_fills_it_on_the_trial_row(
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
    name = min(gate.pins)
    baselines = run_dir.parent / "_baselines"
    baselines.mkdir()
    baseline_install_path(baselines, gate.pins[name]).write_text(
        '{"install": "ci", "source": "tap", "exit_code": 0}', encoding="utf-8"
    )

    def fake_run_node_gate(*args: Any, **kwargs: Any) -> GateResult:
        g = GateResult(ran=True, compiled=True, summary="1 repositories; 1 exit non-zero")
        g.by_service[name] = {"exit_nonzero": True, "baseline_exit_nonzero": None}
        return g

    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    abx_harness._apply_node_gate(
        trial, {name: tmp_path / "wt" / name}, _task(), gate, run_dir, "x", 1
    )
    assert "gate_error" not in trial.score.detail, trial.score.detail.get("gate_error")
    row = trial.score.detail["gate"]["by_service"][name]
    assert row["baseline_exit_nonzero"] is False, "the baseline exited 0: the exit is the arm's"


# --- the dump and the runbook ---------------------------------------------------------------------


def test_flow_facts_carries_the_keys_into_failed_rows() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "before": {
                "built": "failure",
                "failure_tail": UNCAUGHT,
                "failure_class": "uncaught_exception",
                "source": "tap",
                "exit_nonzero": True,
                "baseline_exit_nonzero": None,
            }
        },
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    (row,) = facts["failed_rows"]
    assert row["exit_nonzero"] is True and row["baseline_exit_nonzero"] is None
