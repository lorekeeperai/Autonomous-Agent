"""JUnit XML printed on stdout is parsed before a row is filed ``unmeasured``.

A test script that pipes its results through an xunit formatter without redirecting them leaves no
report file: the document is in the run's output. ``outcomes`` reads a ``<testsuites>`` /
``<testsuite>`` document found in the output, after every other reader and before the exit code:
``source: junit_stdout``, ids as a JUnit file's. A cached baseline that was filed ``exit_code``
with such a document in its kept tail is computed again instead of read.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    SOURCES,
    RepoRun,
    baseline_cache_path,
    baseline_install_path,
    baseline_outcomes_node,
    baseline_source,
    outcomes,
    parse_junit_text,
)
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap
from tests.harness.test_node_gate_gate import _corpus_repo

ROOT = Path(__file__).resolve().parents[2]

DOCUMENT = """<?xml version="1.0"?>
<testsuites>
  <testsuite tests="2" failures="1" errors="0" name="journal posts an entry">
    <testcase name="#1 should be truthy">
      <system-out>2026-01-01T00:00:00.000Z - \x1b[33mwarn\x1b[39m: could not connect
</system-out>
    </testcase>
    <testcase name="#2 should be strictly equal">
      <failure>expected 1, got 2</failure>
    </testcase>
  </testsuite>
  <testsuite tests="1" failures="0" errors="0" name="journal reads an entry">
    <testcase name="#3 should be truthy"/>
  </testsuite>
</testsuites>
"""
PRINTED = f"\n> @tiny/alpha@1.0.0 test\n> tape 'test/**/*.js' | formatter\n\n{DOCUMENT}"
EXPECTED = {
    "journal posts an entry::should be truthy": "pass",
    "journal posts an entry::should be strictly equal": "fail",
    "journal reads an entry::should be truthy": "pass",
}


def test_the_source_sits_after_every_reader_and_before_the_exit_code() -> None:
    assert SOURCES[-2:] == ("junit_stdout", "exit_code")
    assert SOURCES[:5] == ("junit", "jest_json", "tap", "jest", "summary")


def test_a_document_in_the_output_is_read_as_a_junit_file_would_be() -> None:
    assert parse_junit_text(PRINTED) == EXPECTED, "control codes inside it do not spoil the read"


def test_bare_testsuite_elements_without_a_root_are_read() -> None:
    printed = (
        "noise\n"
        '<testsuite name="one"><testcase name="a"/></testsuite>\n'
        "between\n"
        '<testsuite name="two"><testcase name="b"><error>x</error></testcase></testsuite>\n'
    )
    assert parse_junit_text(printed) == {"one::a": "pass", "two::b": "fail"}


@pytest.mark.parametrize(
    "printed",
    [
        "",
        "all green\n",
        "<testsuites><testsuite name='cut'><testcase name='a'/>",  # cut short
        "<testsuites></testsuites>",  # no case
        "see <testsuite> in the docs\n",
        '<testsuites><testsuite name="s"><testcase name="a"/></testsuite> & </testsuites>',
    ],
)
def test_output_without_a_readable_document_yields_nothing(printed: str) -> None:
    assert parse_junit_text(printed) == {}


def test_outcomes_names_the_source(tmp_path: Path) -> None:
    found, source = outcomes("alpha", tmp_path, PRINTED, 0, since=0.0)
    assert source == "junit_stdout"
    assert found == {f"alpha::{key}": outcome for key, outcome in EXPECTED.items()}


def test_output_without_one_stays_the_exit_code(tmp_path: Path) -> None:
    found, source = outcomes("alpha", tmp_path, "ran something\n", 0, since=0.0)
    assert source == "exit_code" and found == {exit_id("alpha"): "pass"}


def test_tap_in_the_output_still_wins(tmp_path: Path) -> None:
    _, source = outcomes("alpha", tmp_path, tap("ok one") + DOCUMENT, 0, since=0.0)
    assert source == "tap"


def test_the_gate_row_is_measured_and_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {f"alpha::{key}": "pass" for key in EXPECTED}
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(PRINTED, exit_code=1), "quiet": canned("ran something\n")},
        {"alpha": baseline, "quiet": {exit_id("quiet"): "pass"}},
    )
    row = g.by_service["alpha"]
    assert row["source"] == "junit_stdout"
    assert "unmeasured" not in row and "output_tail" not in row
    assert (row["tests"], row["failures"]) == (3, 1)
    assert row["regressions"] == ["alpha::journal posts an entry::should be strictly equal"]
    assert g.by_service["quiet"]["unmeasured"] is True, "a run that printed none stays unmeasured"
    assert g.summary.endswith("; 1 unmeasured; verified 1 of 2 changed repositories")


def test_a_file_baseline_and_a_printed_row_are_one_id_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: canned(PRINTED, exit_code=1))
    pins: dict[str, Any] = {"alpha": object()}
    g = node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: {f"alpha::{key}": "pass" for key in EXPECTED},
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
        baseline_source_for=lambda name: "junit",
    )
    row = g.by_service["alpha"]
    assert "comparison" not in row and "reread_from" not in row
    assert len(row["regressions"]) == 1


# --- the baseline ---------------------------------------------------------------------------------


def _fake_run(stdout: str, calls: list[int]) -> Any:
    def fake(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        calls.append(1)
        return RepoRun(exit_code=0, stdout=stdout, elapsed_s=0.1, installed=True, timed_out=False)

    return fake


def test_a_baseline_is_read_from_the_document_it_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(PRINTED, calls))
    cache = tmp_path / "cache"
    found = baseline_outcomes_node(
        tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
    )
    assert found == {f"alpha::{key}": outcome for key, outcome in EXPECTED.items()}
    assert baseline_source(cache, member) == "junit_stdout"


def test_a_cached_exit_code_baseline_whose_tail_shows_a_document_is_computed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    baseline_cache_path(cache, member).write_text(
        json.dumps({exit_id("alpha"): "pass"}), encoding="utf-8"
    )
    baseline_install_path(cache, member).write_text(
        json.dumps(
            {
                "install": "ci",
                "source": "exit_code",
                "exit_code": 0,
                "output_tail": '    <testcase name="#3 should be truthy"/>\n  </testsuite>\n</testsuites>',
            }
        ),
        encoding="utf-8",
    )
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(PRINTED, calls))
    found = baseline_outcomes_node(
        tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
    )
    assert calls == [1], "the stale record was not trusted"
    assert len(found) == 3 and baseline_source(cache, member) == "junit_stdout"
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == found


@pytest.mark.parametrize(
    "sidecar",
    [
        {"install": "ci", "source": "exit_code", "exit_code": 0, "output_tail": "all quiet"},
        {"install": "ci", "source": "exit_code", "exit_code": 0},
        {"install": "ci", "source": "tap", "exit_code": 0, "output_tail": "</testsuites>"},
        None,
    ],
)
def test_every_other_cached_baseline_is_read_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: dict[str, Any] | None
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    kept = {exit_id("alpha"): "pass"}
    baseline_cache_path(cache, member).write_text(json.dumps(kept), encoding="utf-8")
    if sidecar is not None:
        baseline_install_path(cache, member).write_text(json.dumps(sidecar), encoding="utf-8")
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(PRINTED, calls))
    found = baseline_outcomes_node(
        tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
    )
    assert found == kept and calls == []


def test_the_docs_name_the_source() -> None:
    guide = (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8")
    assert "`source: junit_stdout`" in guide
