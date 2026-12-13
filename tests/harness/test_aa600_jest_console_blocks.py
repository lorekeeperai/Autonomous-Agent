"""A jest ``● Console`` block is not a failing test, and jest's JSON result is preferred over its
text when the run wrote one.

``node_gate.parse_jest`` reads the ``● <text>`` lines of the default reporter as failure headers.
Two rules keep the non-test headers out: the header's own text (``Console``, the warning families)
and its place (a header under a ``PASS <file>`` line cannot be a failure). ``plan`` asks a plain
``jest`` script for its JSON result (``--json --outputFile``), which ``outcomes`` reads before any
text.

Hermetic: text and ``tmp_path`` files only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.node_gate import (
    JEST_JSON_REPORT,
    NODE_BASELINE_VERSION,
    SOURCES,
    outcomes,
    parse_jest,
    parse_jest_json,
    plan,
)

#: The default reporter of a green run that logs: no verbose line, two files, three Console blocks.
DEFAULT_GREEN_WITH_CONSOLE = """\
> @tiny/alpha@1.0.0 test
> jest

PASS test/unit/ledger.test.js
  ● Console

    console.log
      ledger started on port 0

      at Object.log (src/ledger.js:12:13)

    console.warn
      retrying in 10 ms

      at Object.warn (src/ledger.js:40:15)

PASS test/unit/rates.test.js
  ● Console

    console.error
      rate table is empty

      at Object.error (src/rates.js:7:11)

Test Suites: 2 passed, 2 total
Tests:       5 passed, 5 total
Snapshots:   0 total
Time:        1.204 s
Ran all test suites.
"""

#: The default reporter of a red run that logs: one Console block, one real failure header.
DEFAULT_RED_WITH_CONSOLE = """\
PASS test/unit/ledger.test.js
  ● Console

    console.log
      ledger started on port 0

FAIL test/unit/rates.test.js
  ● Console

    console.error
      rate table is empty

  ● rates › rejects a negative amount

    expect(received).toBe(expected) // Object.is equality

    Expected: 400
    Received: 200

Test Suites: 1 failed, 1 passed, 2 total
Tests:       1 failed, 4 passed, 5 total
"""

VERBOSE_WITH_CONSOLE = """\
PASS test/unit/ledger.test.js
  ledger
    ✓ opens an account (3 ms)
    ✓ closes an account (1 ms)

  ● Console

    console.log
      ledger started on port 0

FAIL test/unit/rates.test.js
  rates
    ✓ reads the table
    ✕ rejects a negative amount (2 ms)
    ✓ rounds half up

  ● Console

    console.error
      rate table is empty

  ● rates › rejects a negative amount

    expect(received).toBe(expected) // Object.is equality
"""


def _jest_json(root: str) -> dict[str, object]:
    return {
        "numTotalTests": 4,
        "testResults": [
            {
                "name": f"{root}/test/unit/ledger.test.js",
                "status": "passed",
                "message": "",
                "assertionResults": [
                    {"ancestorTitles": ["ledger"], "title": "opens an account", "status": "passed"},
                    {
                        "ancestorTitles": ["ledger", "closing"],
                        "title": "closes an account",
                        "status": "passed",
                    },
                    {"ancestorTitles": ["ledger"], "title": "audits", "status": "pending"},
                ],
            },
            {
                "name": f"{root}/test/unit/rates.test.js",
                "status": "failed",
                "message": "",
                "assertionResults": [
                    {
                        "ancestorTitles": ["rates"],
                        "title": "rejects a negative amount",
                        "status": "failed",
                    },
                    {"ancestorTitles": [], "title": "rounds half up", "status": "passed"},
                ],
            },
            {
                "name": f"{root}/test/unit/broken.test.js",
                "status": "failed",
                "message": "Cannot find module '../src/broken'",
                "assertionResults": [],
            },
        ],
    }


# --- the text parser ------------------------------------------------------------------------------


def test_console_blocks_of_a_green_default_run_are_not_failures() -> None:
    assert parse_jest(DEFAULT_GREEN_WITH_CONSOLE) == {}


def test_a_real_failure_header_still_counts_beside_console_blocks() -> None:
    assert parse_jest(DEFAULT_RED_WITH_CONSOLE) == {"rates::rejects a negative amount": "fail"}


def test_verbose_output_with_console_blocks_keeps_the_real_count() -> None:
    result = parse_jest(VERBOSE_WITH_CONSOLE)
    assert len(result) == 5
    assert sorted(result.values()) == ["fail", "pass", "pass", "pass", "pass"]
    assert result["test/unit/rates.test.js::rejects a negative amount"] == "fail"


def test_a_header_under_a_passing_file_is_never_a_failure() -> None:
    text = "PASS test/a.test.js\n  ● Some notice jest printed for the file\n"
    assert parse_jest(text) == {}


def test_notice_headers_are_not_failures_even_without_a_file() -> None:
    for notice in (
        "Console",
        "Deprecation Warning:",
        "Validation Warning:",
        "Cannot log after tests are done. Did you forget to wait for something async in your test?",
    ):
        assert parse_jest(f"  ● {notice}\n") == {}, notice


def test_a_suite_that_failed_to_run_is_still_a_failure() -> None:
    assert parse_jest("FAIL test/a.test.js\n  ● Test suite failed to run\n") == {
        "test/a.test.js::Test suite failed to run": "fail"
    }


# --- jest's JSON result ---------------------------------------------------------------------------


def test_parse_jest_json_reads_every_assertion(tmp_path: Path) -> None:
    report = tmp_path / "result.json"
    report.write_text(json.dumps(_jest_json(str(tmp_path))), encoding="utf-8")
    assert parse_jest_json(report, tmp_path) == {
        "test/unit/ledger.test.js::ledger › opens an account": "pass",
        "test/unit/ledger.test.js::ledger › closing › closes an account": "pass",
        "test/unit/rates.test.js::rates › rejects a negative amount": "fail",
        "test/unit/rates.test.js::rounds half up": "pass",
        "test/unit/broken.test.js::Test suite failed to run": "fail",
    }, "the pending case is absent; a file without assertions that failed is one failure"


def test_parse_jest_json_reads_the_container_mount_like_the_local_tree(tmp_path: Path) -> None:
    local = tmp_path / "local.json"
    local.write_text(json.dumps(_jest_json(str(tmp_path))), encoding="utf-8")
    mounted = tmp_path / "mounted.json"
    mounted.write_text(json.dumps(_jest_json(node_gate.CONTAINER_WORKDIR)), encoding="utf-8")
    assert parse_jest_json(mounted, tmp_path) == parse_jest_json(local, tmp_path)


def test_parse_jest_json_skips_what_does_not_parse(tmp_path: Path) -> None:
    assert parse_jest_json(tmp_path / "absent.json", tmp_path) == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    assert parse_jest_json(bad, tmp_path) == {}
    bad.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert parse_jest_json(bad, tmp_path) == {}


def test_outcomes_prefers_the_json_result_over_console_text(tmp_path: Path) -> None:
    since = time.time() - 5
    report = tmp_path / JEST_JSON_REPORT
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(_jest_json(str(tmp_path))), encoding="utf-8")
    result, source = outcomes("alpha", tmp_path, DEFAULT_GREEN_WITH_CONSOLE, 1, since)
    assert source == "jest_json"
    assert len(result) == 5
    assert sum(1 for outcome in result.values() if outcome == "fail") == 2
    assert all(key.startswith("alpha::") for key in result)


def test_outcomes_ignores_a_json_result_older_than_the_run(tmp_path: Path) -> None:
    report = tmp_path / JEST_JSON_REPORT
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(_jest_json(str(tmp_path))), encoding="utf-8")
    result, source = outcomes("alpha", tmp_path, DEFAULT_GREEN_WITH_CONSOLE, 0, time.time() + 60)
    # The stale file is not read; jest's own `Tests:` line gives the counts.
    assert source == "summary" and set(result.values()) == {"pass"}


def test_green_console_text_alone_reads_as_a_passing_run(tmp_path: Path) -> None:
    result, source = outcomes("alpha", tmp_path, DEFAULT_GREEN_WITH_CONSOLE, 0, time.time())
    # No Console block is a failure, and jest's `Tests:` line gives the counts.
    assert source == "summary" and set(result.values()) == {"pass"}
    assert len(result) == 5


def test_sources_place_the_json_result_before_the_text() -> None:
    assert SOURCES[:4] == ("junit", "jest_json", "tap", "jest")
    assert SOURCES[-1] == "exit_code"
    assert NODE_BASELINE_VERSION >= 3, "the parse changed what a cached baseline measures"


# --- the plan asks a plain jest script for it -----------------------------------------------------


def _repo(tmp_path: Path, scripts: dict[str, str], *, yarn: bool = False) -> Path:
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": scripts}), encoding="utf-8"
    )
    if yarn:
        (tmp_path / "yarn.lock").write_text("", encoding="utf-8")
    return tmp_path


def test_plan_asks_a_plain_jest_script_for_its_json_result(tmp_path: Path) -> None:
    flags = f"--json --outputFile={JEST_JSON_REPORT.as_posix()}"
    assert plan(_repo(tmp_path, {"test": "jest"})).test == f"npm run test -- {flags}"
    assert (
        plan(_repo(tmp_path, {"test:unit": "NODE_ENV=test npx jest --runInBand test/unit"})).test
        == f"npm run test:unit -- {flags}"
    )
    assert plan(_repo(tmp_path, {"test": "cross-env TZ=UTC jest --ci"})).test == (
        f"npm run test -- {flags}"
    )


def test_plan_passes_the_flags_to_yarn_without_a_separator(tmp_path: Path) -> None:
    flags = f"--json --outputFile={JEST_JSON_REPORT.as_posix()}"
    assert plan(_repo(tmp_path, {"test": "jest"}, yarn=True)).test == (
        f"corepack yarn run test {flags}"
    )


def test_plan_leaves_every_other_script_as_it_was(tmp_path: Path) -> None:
    for script in (
        "tape 'test/**/*.test.js'",
        "npm run test:unit",
        "jest && eslint .",
        "jest | tee out.txt",
        "eslint . ; jest",
        "jest --json --outputFile=mine.json",
        "ts-jest-runner",
        "mocha",
    ):
        assert plan(_repo(tmp_path, {"test": script})).test == "npm run test", script
