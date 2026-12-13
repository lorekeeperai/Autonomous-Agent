"""Tests for the pure half of `autonomous_agent/harness/node_gate.py`: ids and parsers.

The Node gate is differential like the Maven one, so it needs *which* tests changed state, and
the Mojaloop repositories report that in three shapes: JUnit XML written by jest-junit, tap-xunit
or mocha-junit, TAP 13 on stdout (tape), or jest's verbose text. The fixtures under
`fixtures/node_reports/` pin each shape as the tools print it; the parsers must agree on the one
id shape `<suite>::<name>` that `outcomes` prefixes with the repository.

No docker, no network, no subprocess: every test reads a fixture or a `tmp_path`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.node_gate import SOURCES, outcomes, parse_jest, parse_junit, parse_tap

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "node_reports"
JEST_JUNIT = FIXTURES / "jest-junit.xml"
TAP_XUNIT = FIXTURES / "tap-xunit.xml"
TAPE = FIXTURES / "tape.tap"
JEST_VERBOSE = FIXTURES / "jest-verbose.txt"

#: A mocha-junit report: `classname` is the test's title, `name` the full title (describe path +
#: title). Inline because it is the one shape of the three without a committed fixture file.
MOCHA_JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="Mocha Tests" time="0.1" tests="2" failures="1">
  <testsuite name="Root Suite" timestamp="2026-11-02T10:00:00" tests="0" time="0" failures="0">
  </testsuite>
  <testsuite name="participants" timestamp="2026-11-02T10:00:00" tests="2" time="0.1" failures="1">
    <testcase name="participants lists the active ones" time="0.01" classname="lists the active ones">
    </testcase>
    <testcase name="participants pauses one" time="0.02" classname="pauses one">
      <failure message="expected 200 to equal 202" type="AssertionError"><![CDATA[AssertionError: expected 200 to equal 202
    at Context.<anonymous> (test/participants.test.js:20:5)]]></failure>
    </testcase>
  </testsuite>
</testsuites>
"""


def test_sources_name_the_origins_in_precedence_order() -> None:
    # jest's JSON result is among the origins, after JUnit and before any text;
    # a runner's stdout summary comes after every per-test shape.
    assert SOURCES == (
        "junit",
        "jest_json",
        "tap",
        "jest",
        "summary",
        "junit_stdout",
        "exit_code",
    )


def test_test_id_shape_and_sanitising() -> None:
    # Through the module: a bare `test_id` in this namespace would be collected as a test.
    assert node_gate.test_id("r", "a#b", "x|y,z\nw") == "r::a b::x y z w"


def test_parse_junit_jest_junit_shape() -> None:
    assert parse_junit([JEST_JUNIT]) == {
        "quotes handlers POST::returns 202 for a valid quote": "pass",
        "quotes handlers POST::rejects a paused bank": "fail",
        "quotes handlers POST::handles 3 odd names across lines": "pass",
    }, "suite from classname; the skipped case is absent; the odd name is sanitised"


def test_parse_junit_tap_xunit_shape() -> None:
    assert parse_junit([TAP_XUNIT]) == {
        "test/unit/handlers.test.js::should be equal": "pass",
        "test/unit/handlers.test.js::should be truthy": "fail",
    }, "no classname: the suite falls back to testsuite@name; the '#N' ordinal is dropped (AA-633)"


def test_parse_junit_mocha_shape(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text(MOCHA_JUNIT, encoding="utf-8")
    assert parse_junit([report]) == {
        "lists the active ones::participants lists the active ones": "pass",
        "pauses one::participants pauses one": "fail",
    }


def test_parse_junit_ignores_a_file_that_does_not_parse(tmp_path: Path) -> None:
    """An arm's half-written report must not fail the gate - it would fail every trial equally."""
    truncated = tmp_path / "junit-truncated.xml"
    truncated.write_text('<testsuites><testsuite name="x"><testcase name="y"', encoding="utf-8")
    missing = tmp_path / "never-written.xml"
    assert parse_junit([truncated, TAP_XUNIT, missing]) == parse_junit([TAP_XUNIT])


def test_parse_junit_suite_falls_back_to_the_file_stem(tmp_path: Path) -> None:
    report = tmp_path / "xunit-handlers.xml"
    report.write_text('<testsuite><testcase name="works"/></testsuite>', encoding="utf-8")
    assert parse_junit([report]) == {"xunit-handlers::works": "pass"}


def test_parse_tap_ok_not_ok_and_directives() -> None:
    result = parse_tap(TAPE.read_text(encoding="utf-8"))
    assert result["tap::pause bank > should be equal"] == "pass"
    assert result["tap::pause bank > should be truthy"] == "fail"
    assert not [k for k in result if "skipped" in k or "later" in k], "SKIP and TODO are omitted"
    assert not [k for k in result if "operator" in k or "expected" in k], "YAML lines are not tests"
    assert len(result) == 3, result


def test_parse_tap_flattens_subtests() -> None:
    result = parse_tap(TAPE.read_text(encoding="utf-8"))
    assert result["tap::inner > inner ok"] == "pass"


def test_parse_tap_node_test_runner_subtest_result_lines() -> None:
    """node:test prints the subtest's own `ok` at the subtest comment's indentation: that line is
    the subtest's result under *its* parent, not an assertion inside the subtest."""
    text = (
        "TAP version 13\n"
        "# Subtest: outer\n"
        "    # Subtest: inner\n"
        "        ok 1 - inner ok\n"
        "        1..1\n"
        "    ok 1 - inner\n"
        "    1..1\n"
        "ok 1 - outer\n"
        "1..1\n"
    )
    assert parse_tap(text) == {
        "tap::outer > inner > inner ok": "pass",
        "tap::outer > inner": "pass",
        "tap::outer": "pass",
    }


def test_parse_tap_without_a_parent_comment_keys_the_bare_name() -> None:
    assert parse_tap("TAP version 13\nok 1 - alone\nnot ok 2 broken\n1..2\n") == {
        "tap::alone": "pass",
        "tap::broken": "fail",
    }


def test_parse_tap_ignores_text_that_is_not_tap() -> None:
    assert parse_tap("> repo@1.0.0 test\n> jest\n\nokay then\n") == {}


def test_parse_jest_verbose_lines() -> None:
    assert parse_jest(JEST_VERBOSE.read_text(encoding="utf-8")) == {
        "src/handlers/quotes.test.js::returns 202": "pass",
        "src/handlers/parties.test.js::rejects a paused bank": "fail",
    }, "the skipped line is absent and the failure header adds nothing beside verbose lines"


def test_parse_jest_failure_headers_when_no_verbose_lines() -> None:
    text = (
        "FAIL src/handlers/parties.test.js\n"
        "  ● parties › rejects a paused bank\n"
        "\n"
        "    expect(received).toBe(expected)\n"
        "\n"
        "Tests:       1 failed, 1 total\n"
    )
    assert parse_jest(text) == {"parties::rejects a paused bank": "fail"}


def test_parse_jest_header_without_a_describe_falls_back_to_the_file_or_jest() -> None:
    assert parse_jest("FAIL src/a.test.js\n  ● fails alone\n") == {
        "src/a.test.js::fails alone": "fail"
    }
    assert parse_jest("  ● fails alone\n") == {"jest::fails alone": "fail"}


def _repo_with_reports(tmp_path: Path, since: float) -> Path:
    repo_dir = tmp_path / "quoting-service"
    fresh = repo_dir / "test" / "results" / "junit.xml"
    fresh.parent.mkdir(parents=True)
    shutil.copyfile(JEST_JUNIT, fresh)
    stale = repo_dir / "coverage" / "junit.xml"
    stale.parent.mkdir(parents=True)
    shutil.copyfile(TAP_XUNIT, stale)
    os.utime(stale, (since - 10, since - 10))
    vendored = repo_dir / "node_modules" / "x" / "junit.xml"
    vendored.parent.mkdir(parents=True)
    vendored.write_text(MOCHA_JUNIT, encoding="utf-8")
    return repo_dir


def test_outcomes_prefers_junit_files_modified_after_since(tmp_path: Path) -> None:
    since = 1_700_000_000.0
    repo_dir = _repo_with_reports(tmp_path, since)
    tap_stdout = TAPE.read_text(encoding="utf-8")
    result, source = outcomes("quoting-service", repo_dir, tap_stdout, 1, since)
    assert source == "junit"
    assert result == {
        "quoting-service::quotes handlers POST::returns 202 for a valid quote": "pass",
        "quoting-service::quotes handlers POST::rejects a paused bank": "fail",
        "quoting-service::quotes handlers POST::handles 3 odd names across lines": "pass",
    }, "only the fresh file counts: not the stale coverage copy, never node_modules"


def test_outcomes_falls_back_to_tap_then_jest(tmp_path: Path) -> None:
    repo_dir = tmp_path / "ml-api-adapter"
    repo_dir.mkdir()
    tap_result, tap_source = outcomes(
        "ml-api-adapter", repo_dir, TAPE.read_text(encoding="utf-8"), 1, 0.0
    )
    assert tap_source == "tap"
    assert tap_result["ml-api-adapter::tap::pause bank > should be equal"] == "pass"
    assert tap_result["ml-api-adapter::tap::pause bank > should be truthy"] == "fail"
    jest_result, jest_source = outcomes(
        "ml-api-adapter", repo_dir, JEST_VERBOSE.read_text(encoding="utf-8"), 1, 0.0
    )
    assert jest_source == "jest"
    assert jest_result == {
        "ml-api-adapter::src/handlers/quotes.test.js::returns 202": "pass",
        "ml-api-adapter::src/handlers/parties.test.js::rejects a paused bank": "fail",
    }


def test_outcomes_exit_code_pseudo_test(tmp_path: Path) -> None:
    repo_dir = tmp_path / "central-ledger"
    repo_dir.mkdir()
    assert outcomes("central-ledger", repo_dir, "> central-ledger@17.0.0 test\n", 0, 0.0) == (
        {"central-ledger::test::exit": "pass"},
        "exit_code",
    )
    assert outcomes("central-ledger", repo_dir, "", 1, 0.0) == (
        {"central-ledger::test::exit": "fail"},
        "exit_code",
    )


def test_outcomes_ignores_an_empty_fresh_report(tmp_path: Path) -> None:
    """A fresh report with no test cases is not a parse: TAP on stdout is still consulted."""
    repo_dir = tmp_path / "central-services-shared"
    (repo_dir / "test" / "results").mkdir(parents=True)
    (repo_dir / "test" / "results" / "xunit.xml").write_text(
        "<testsuites></testsuites>", encoding="utf-8"
    )
    _, source = outcomes(
        "central-services-shared", repo_dir, TAPE.read_text(encoding="utf-8"), 0, 0.0
    )
    assert source == "tap"
