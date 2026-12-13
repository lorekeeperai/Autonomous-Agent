"""Gate rows say what they read.

(a) A runner's verbose text names a suite that failed to load under its failure header: a row read
from text names such a suite. (b) A suite an arm wrote that fails to load reads not clean, and
gate-clean counts recorded under the earlier reading are another reading: the report and the dump
say which one a run's cells use, and say so when one document holds both. (c) A single-tree
baseline cached without its module record, and a clone whose history lacks its pin, are named at
launch.
"""

from __future__ import annotations

import inspect
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, maven, node_gate
from autonomous_agent.harness.abx_harness import Trial

# --- (a) the text reader -------------------------------------------------------------------------

VERBOSE_WITH_A_SUITE_THAT_DID_NOT_LOAD = """\
PASS test/unit/ledger.test.js
  ledger
    ✓ opens (3 ms)
    ✕ closes (5 ms)
FAIL test/unit/broken.test.js
  ● Test suite failed to run

    Cannot find module '../src/missing' from 'test/unit/broken.test.js'

FAIL test/unit/half.test.js
  half
    ✕ adds (1 ms)

  ● half › adds

    expect(received).toBe(expected)

  ● Console

    console.log
"""


def test_a_suite_that_failed_to_load_is_named_beside_verbose_lines() -> None:
    read = node_gate.parse_jest(VERBOSE_WITH_A_SUITE_THAT_DID_NOT_LOAD)
    assert read == {
        "test/unit/ledger.test.js::opens": "pass",
        "test/unit/ledger.test.js::closes": "fail",
        f"test/unit/broken.test.js::{node_gate.JEST_SUITE_FAILED}": "fail",
        "test/unit/half.test.js::adds": "fail",
    }
    # The row names the file as a suite that failed to run.
    row = {f"part-one::{key}": value for key, value in read.items()}
    assert node_gate.suites_failed("part-one", row) == ["test/unit/broken.test.js"]


def test_the_other_headers_still_add_nothing_beside_verbose_lines() -> None:
    read = node_gate.parse_jest(VERBOSE_WITH_A_SUITE_THAT_DID_NOT_LOAD)
    assert not any("half › adds" in key or "Console" in key for key in read)
    # A header under a passing file is never a failure, whatever it says.
    passing_file = "PASS a.test.js\n  ✓ one\n  ● Test suite failed to run\n"
    assert node_gate.parse_jest(passing_file) == {"a.test.js::one": "pass"}


def test_text_without_verbose_lines_is_read_as_before() -> None:
    plain = "FAIL a.test.js\n  ● Test suite failed to run\n\n  ● group › does it\n"
    assert node_gate.parse_jest(plain) == {
        f"a.test.js::{node_gate.JEST_SUITE_FAILED}": "fail",
        "group::does it": "fail",
    }


def test_a_baseline_read_before_this_day_is_completed_from_its_kept_tail() -> None:
    """A cached baseline read from verbose text may hold no such id; its kept
    closing lines do, so the suite still reads as failing at the baseline too."""
    file = "test/unit/broken.test.js"
    current = {f"part-one::{file}::{node_gate.JEST_SUITE_FAILED}": "fail"}
    stale_baseline = {"part-one::test/unit/ledger.test.js::opens": "pass"}
    tail = f"FAIL {file}\n  ● Test suite failed to run\n\nTests: 1 failed\n"
    completed = node_gate.baseline_with_tail_suites("part-one", stale_baseline, tail)
    assert completed is not None
    assert completed[f"part-one::{file}::{node_gate.JEST_SUITE_FAILED}"] == "fail"
    assert stale_baseline == {"part-one::test/unit/ledger.test.js::opens": "pass"}, "a copy"
    entry: dict[str, Any] = {}
    node_gate.mark_suites_failed_to_run("part-one", entry, current, completed, {file})
    assert entry["suites_failed_to_run_why"][node_gate.SUITE_BASELINE_TOO] == 1
    # Without a tail, or a tail that names none, the baseline is the one given.
    assert node_gate.baseline_with_tail_suites("part-one", stale_baseline, None) is stale_baseline
    assert node_gate.baseline_with_tail_suites("part-one", stale_baseline, "ok\n") is stale_baseline
    src = inspect.getsource(node_gate.run_node_gate)
    assert "baseline_with_tail_suites(" in src


# --- (b) the day the reading changed -------------------------------------------------------------

BEFORE = datetime(2026, 11, 12, 23, 59, tzinfo=UTC)
AFTER = datetime(2026, 11, 13, 0, 1, tzinfo=UTC)


def test_the_reading_of_a_set_of_moments() -> None:
    assert node_gate.GATE_CLEAN_READING_CHANGED.isoformat() == "2026-11-13"
    reading = node_gate.gate_clean_reading
    assert reading([BEFORE.timestamp()]) == node_gate.READING_EARLIER
    assert reading([AFTER.isoformat()]) == node_gate.READING_CURRENT
    assert reading([BEFORE, AFTER.timestamp()]) == node_gate.READING_MIXED
    assert reading([]) is None and reading([None, "not a time"]) is None
    assert node_gate.gate_clean_reading_note(node_gate.READING_CURRENT) == ""
    assert "13/11/2026" in node_gate.gate_clean_reading_note(node_gate.READING_EARLIER)
    assert "both" in node_gate.gate_clean_reading_note(node_gate.READING_MIXED)


def _row(arm: str, n: int, gate_started: datetime | None) -> Trial:
    trial = Trial(task_id="t", arm=arm, trial=n, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {"ran": True}
    if gate_started is not None:
        trial.score.detail["gate"]["gate_started_at"] = gate_started.isoformat()
    return trial


def test_the_report_says_which_reading_its_gate_clean_cells_use() -> None:
    earlier = abx_benchmark.gate_clean_reading_lines(
        [_row("a", 1, None)], started_at=BEFORE.timestamp(), toolchain="node"
    )
    assert len(earlier) == 2 and earlier[1] == ""
    assert earlier[0].startswith("> **Gate-clean reading: earlier.**") and "AA-876" in earlier[0]
    mixed = abx_benchmark.gate_clean_reading_lines(
        [_row("a", 1, None), _row("a", 2, AFTER)], started_at=BEFORE.timestamp(), toolchain="node"
    )
    assert mixed[0].startswith("> **Gate-clean reading: mixed.**")
    # A run of the current reading, and a single-tree gate, owe the reader nothing.
    assert (
        abx_benchmark.gate_clean_reading_lines(
            [_row("a", 1, AFTER)], started_at=AFTER.timestamp(), toolchain="node"
        )
        == []
    )
    assert (
        abx_benchmark.gate_clean_reading_lines(
            [_row("a", 1, None)], started_at=BEFORE.timestamp(), toolchain="maven"
        )
        == []
    )
    assert "gate_clean_reading_lines(" in inspect.getsource(abx_benchmark._statistics_block)
    assert "gate_clean_reading_line(" in inspect.getsource(abx_benchmark._rerender)


def test_a_rerender_of_an_older_run_says_so() -> None:
    line = abx_benchmark.gate_clean_reading_line(
        [_row("a", 1, None)], started_at=BEFORE.timestamp(), toolchain="node"
    )
    assert line == (
        "gate clean: this run's cells use the earlier reading (before 13/11/2026, AA-876: a suite "
        "the arm wrote that failed to load did not read not clean) - not comparable with the "
        "gate-clean counts of a run gated from that day on"
    )
    assert (
        abx_benchmark.gate_clean_reading_line(
            [_row("a", 1, AFTER)], started_at=AFTER.timestamp(), toolchain="node"
        )
        == ""
    )


def test_the_dump_carries_the_reading(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "run-meta.json").write_text(
        json.dumps({"started_at": BEFORE.timestamp(), "toolchain": "node", "task": "t"})
    )
    (run / "trials.jsonl").write_text(json.dumps(_row("a", 1, None).as_dict()) + "\n")
    meta = flow_facts._meta(run)
    assert meta is not None
    assert meta["gate_clean_reading"] == {
        "reading": "earlier",
        "changed_on": "2026-11-13",
        "note": node_gate.gate_clean_reading_note("earlier"),
    }
    (run / "run-meta.json").write_text(
        json.dumps({"started_at": BEFORE.timestamp(), "toolchain": "maven", "task": "t"})
    )
    single = flow_facts._meta(run)
    assert single is not None and single["gate_clean_reading"] is None


# --- (c) named at launch -------------------------------------------------------------------------


def test_a_cached_baseline_without_its_module_record_is_named(tmp_path: Path) -> None:
    sha, modules = "a" * 40, ("module-a", "module-b")
    key = maven.baseline_key(sha, modules)
    assert maven.missing_module_record_line(tmp_path, sha, modules) == "", "no baseline, no line"
    (tmp_path / f"baseline-{key}.json").write_text("{}")
    assert maven.missing_module_record_line(tmp_path, sha, modules) == (
        f"gate baseline: no module record for {key} - the gate falls back to the tree walk"
    )
    maven.baseline_modules_path(tmp_path, key).write_text(
        json.dumps({"version": 1, "modules": {}, "tests": {}})
    )
    assert maven.missing_module_record_line(tmp_path, sha, modules) == ""
    assert "missing_module_record_line(" in inspect.getsource(abx_benchmark._run_task)


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


class _Member:
    def __init__(self, name: str, sha: str) -> None:
        self.name, self.pinned_sha = name, sha


def test_a_clone_whose_history_lacks_its_pin_is_named(tmp_path: Path) -> None:
    held = tmp_path / "part-one"
    held.mkdir()
    _git(held, "init", "-q")
    (held / "a.txt").write_text("a")
    _git(held, "add", "a.txt")
    _git(held, "commit", "-q", "-m", "one")
    sha = _git(held, "rev-parse", "HEAD")
    (tmp_path / "part-two").mkdir()
    _git(tmp_path / "part-two", "init", "-q")
    members = [
        _Member("part-one", sha),
        _Member("part-two", "b" * 40),  # a clone without that commit
        _Member("part-three", "c" * 40),  # no clone at all: not this check's to name
        _Member("part-four", ""),  # no pin
    ]
    assert node_gate.clones_without_pin(tmp_path, members) == ["part-two"]
    assert node_gate.clones_without_pin_line(["part-two"], {"part-two": "b" * 40}) == (
        "gate: the clone of part-two lacks its pin bbbbbbbbbbbb - the gate cannot say what an arm "
        "wrote there (a suite that failed to load reads `unknown`)"
    )
    assert "clones_without_pin(" in inspect.getsource(abx_benchmark._run_task)
