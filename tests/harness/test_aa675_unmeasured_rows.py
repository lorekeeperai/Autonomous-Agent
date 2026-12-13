"""An ``unmeasured`` row shows what ran, and a no-op script is no test run.

* an ``unmeasured`` row keeps the last ``FAILURE_TAIL_LINES`` lines of its output as
  ``output_tail``, and so does its baseline (the ``.install`` sidecar, then the row's ``baselines``
  record);
* a repository whose selected test script is a no-op (``true``, ``:``, ``exit 0``, ``echo …``
  only) reads ``built: no-tests``, ``source: none`` like one without a script;
* ``vanished`` (a count) comes with ``vanished_ids``, capped at ``VANISHED_IDS_CAP``;
* the harness's progress lines print ``unmeasured`` instead of ``tests=1`` for such a run.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    BUILT_NO_TESTS,
    FAILURE_TAIL_LINES,
    VANISHED_IDS_CAP,
    RepoRun,
    baseline_install_path,
    baseline_outcomes_node,
    baseline_output_tail,
    baseline_record,
    is_noop_script,
    plan,
)
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap
from tests.harness.test_node_gate_gate import _corpus_repo

CHATTER = "".join(f"line {i}\n" for i in range(1, 61))


# --- the output tail ------------------------------------------------------------------------------


def test_an_unmeasured_row_keeps_its_last_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"quiet": canned(CHATTER), "read": canned(tap("ok one"))},
        {"quiet": {exit_id("quiet"): "pass"}, "read": {"read::tap::one": "pass"}},
    )
    quiet = g.by_service["quiet"]
    assert quiet["unmeasured"] is True
    lines = quiet["output_tail"].split("\n")
    assert len(lines) == FAILURE_TAIL_LINES == 40
    assert lines[0] == "line 21" and lines[-1] == "line 60"
    assert "output_tail" not in g.by_service["read"], "a row that was read needs none"


def test_a_failed_unmeasured_row_keeps_both_tails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"quiet": canned("boom\n", exit_code=1)},
        {"quiet": {exit_id("quiet"): "pass"}},
    )
    row = g.by_service["quiet"]
    assert row["output_tail"] == row["failure_tail"] == "boom"


def _fake_run(stdout: str, exit_code: int = 0) -> Any:
    def fake(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        return RepoRun(
            exit_code=exit_code, stdout=stdout, elapsed_s=0.1, installed=True, timed_out=False
        )

    return fake


def test_the_baseline_sidecar_keeps_the_tail_of_an_unread_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(CHATTER))
    cache = tmp_path / "cache"
    found = baseline_outcomes_node(
        tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
    )
    assert found == {exit_id("alpha"): "pass"}, "the outcomes file keeps its flat shape"
    tail = baseline_output_tail(cache, member)
    assert tail is not None and tail.split("\n")[-1] == "line 60"
    assert len(tail.split("\n")) == FAILURE_TAIL_LINES


def test_a_read_baseline_keeps_no_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(tap("ok one")))
    cache = tmp_path / "cache"
    baseline_outcomes_node(tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm")
    sidecar = json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8"))
    assert "output_tail" not in sidecar
    assert baseline_output_tail(cache, member) is None


def test_a_sidecar_from_before_the_key_has_no_tail(tmp_path: Path) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    assert baseline_output_tail(cache, member) is None
    baseline_install_path(cache, member).write_text('{"install": "ci"}', encoding="utf-8")
    assert baseline_output_tail(cache, member) is None


def test_the_baseline_record_carries_the_tail_of_an_exit_only_baseline() -> None:
    record = baseline_record(
        "alpha",
        {exit_id("alpha"): "pass"},
        source=None,
        elapsed_s=0.0,
        cached=True,
        output_tail="line 60",
    )
    assert record["source"] == "exit_code" and record["output_tail"] == "line 60"
    read = baseline_record(
        "alpha",
        {"alpha::tap::one": "pass"},
        source="tap",
        elapsed_s=0.0,
        cached=True,
        output_tail="stale",
    )
    assert "output_tail" not in read
    without = baseline_record(
        "alpha", {exit_id("alpha"): "pass"}, source=None, elapsed_s=0.0, cached=True
    )
    assert "output_tail" not in without, "a baseline cached before the key"


def test_the_harness_record_reads_the_tail_from_the_sidecar(tmp_path: Path) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    baseline_install_path(cache, member).write_text(
        json.dumps({"install": "ci", "source": "exit_code", "exit_code": 0, "output_tail": "bye"}),
        encoding="utf-8",
    )
    gate = abx_harness.Gate(
        enabled=True, runtime="docker", toolchain="node", pins={"alpha": member}
    )
    found = {exit_id("alpha"): "pass"}
    cached = abx_harness._baseline_record("alpha", found, None, cache, gate, False)
    assert cached["cached"] is True and cached["output_tail"] == "bye"
    reported = {"tests": 1, "failing": 0, "source": "exit_code", "elapsed_s": 2.0}
    computed = abx_harness._baseline_record("alpha", found, reported, cache, gate, False)
    assert computed["cached"] is False and computed["output_tail"] == "bye"


# --- a no-op test script --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        "true",
        " true ",
        ":",
        "exit 0",
        "echo",
        "echo 'No tests defined'",
        'echo "none" && exit 0',
        "echo a; true",
    ],
)
def test_a_noop_script_is_recognised(script: str) -> None:
    assert is_noop_script(script) is True


@pytest.mark.parametrize(
    "script",
    [
        "runner test/*.js",
        "exit 1",
        "false",
        "echo start && runner test",
        "echo $(runner test)",
        "echo `runner test`",
        "echo done > report.txt",
        "echo a | runner",
        "truetest",
        "",
    ],
)
def test_anything_else_is_a_test_script(script: str) -> None:
    assert is_noop_script(script) is False


def _manifest(repo: Path, scripts: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "package.json").write_text(json.dumps({"name": "tiny", "scripts": scripts}), "utf-8")


def test_plan_runs_nothing_for_a_noop_selected_script(tmp_path: Path) -> None:
    _manifest(tmp_path / "noop", {"test:xunit": "true", "lint": "true"})
    assert plan(tmp_path / "noop").test is None
    # The selected script is the first of TEST_SCRIPTS: a later one is not picked instead.
    _manifest(tmp_path / "first", {"test:xunit": "true", "test": "runner test"})
    assert plan(tmp_path / "first").test is None
    _manifest(tmp_path / "real", {"test": "runner test", "test:functional": "echo none"})
    assert plan(tmp_path / "real").test == "npm run test"


def test_a_noop_repository_reads_no_tests_and_asks_for_no_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clone = tmp_path / "arm" / "noop"
    _manifest(clone, {"test:xunit": "true"})
    ran: list[str] = []
    asked: list[str] = []
    monkeypatch.setattr(node_gate, "run_repo", lambda repo_dir, *a, **k: ran.append(repo_dir.name))

    def baseline_for(name: str) -> dict[str, str]:
        asked.append(name)
        return {}

    g = node_gate.run_node_gate(
        {"noop": clone},
        {"noop": object()},  # type: ignore[dict-item]
        baseline_for,
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )
    row = g.by_service["noop"]
    assert (row["built"], row["source"], row["tests"]) == (BUILT_NO_TESTS, "none", 0)
    assert "unmeasured" not in row and ran == [] and asked == []
    assert "unmeasured" not in g.summary


def test_a_noop_baseline_is_empty_with_source_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha", scripts={"test:xunit": "true"})
    ran: list[str] = []
    monkeypatch.setattr(node_gate, "run_repo", lambda repo_dir, *a, **k: ran.append(repo_dir.name))
    cache = tmp_path / "cache"
    found = baseline_outcomes_node(
        tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
    )
    assert found == {} and ran == []
    assert node_gate.baseline_source(cache, member) == "none"


# --- vanished ids ---------------------------------------------------------------------------------


def test_vanished_names_its_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"svc": canned(tap("ok one"))},
        {"svc": {"svc::tap::one": "pass", "svc::tap::two": "pass", "svc::tap::three": "pass"}},
    )
    row = g.by_service["svc"]
    assert row["vanished"] == 2
    assert row["vanished_ids"] == ["svc::tap::three", "svc::tap::two"]
    assert row["regressions"] == [], "a readable run that lost ids regresses nothing, as before"


def test_vanished_ids_are_capped_and_the_count_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {f"svc::tap::t{i:02d}": "pass" for i in range(30)}
    g = run_gate_over(tmp_path, monkeypatch, {"svc": canned(tap("ok t00"))}, {"svc": baseline})
    row = g.by_service["svc"]
    assert VANISHED_IDS_CAP == 20
    assert row["vanished"] == 29
    assert row["vanished_ids"] == [f"svc::tap::t{i:02d}" for i in range(1, 21)]


def test_nothing_vanished_names_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = run_gate_over(
        tmp_path, monkeypatch, {"svc": canned(tap("ok one"))}, {"svc": {"svc::tap::one": "pass"}}
    )
    assert "vanished" not in g.by_service["svc"] and "vanished_ids" not in g.by_service["svc"]


# --- the progress lines ---------------------------------------------------------------------------


def test_the_progress_line_prints_unmeasured_for_an_exit_only_run() -> None:
    text = abx_harness._gate_progress_text
    end = {"built": "success", "tests": 1, "elapsed_s": 3.0, "source": "exit_code"}
    assert text("alpha", "end", end) == "alpha end built=success unmeasured elapsed=3 s"
    baseline = {"tests": 1, "elapsed_s": 3.0, "failing": 0, "source": "exit_code"}
    assert text("alpha", "baseline_end", baseline) == "baseline alpha end unmeasured elapsed=3 s"


def test_the_progress_line_of_a_read_run_is_unchanged() -> None:
    text = abx_harness._gate_progress_text
    end = {"built": "success", "tests": 17, "elapsed_s": 21.0, "source": "tap"}
    assert text("alpha", "end", end) == "alpha end built=success tests=17 elapsed=21 s"
    assert text("alpha", "end", {"built": "success", "tests": 1, "elapsed_s": 21.0}) == (
        "alpha end built=success tests=1 elapsed=21 s"
    ), "an event without a source says what it always said"
    assert text("alpha", "baseline_end", {"tests": 1, "elapsed_s": 1.0, "source": "tap"}) == (
        "baseline alpha end tests=1 elapsed=1 s"
    )
