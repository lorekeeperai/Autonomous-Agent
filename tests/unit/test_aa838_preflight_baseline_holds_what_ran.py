"""The preflight baseline holds what ran.

1. a reported entry that names a module (a directory of the workspace) instead of a test is moved
   into `modules_not_compiling` with a finding, not dropped - a baseline that does not hold a module
   which never compiled reads that module's failure as the change's;
2. a Node repository whose test script writes no report file is asked for one from the command
   line - its own reporter script when it has one, else the runner's built-in machine-readable
   output - and the product parses the runner's JSON result where no JUnit file speaks for the
   repository, so the baseline is the files' and not the agent's list.

No model, no docker: fake agents and files written into `tmp_path`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from autonomous_agent.nodes.test_preflight import (
    JEST_JSON_REPORT,
    NODE_PREFLIGHT_TASK,
    NODE_REPORT_SENTENCE,
    NODE_TEST_PREFLIGHT_PROMPT,
    PHASE_IDS_DROPPED,
    PHASE_MODULES_MOVED,
    PREFLIGHT_TASK,
    WHY_MODULE,
    FailingTest,
    PreflightReport,
    TestPreflight,
    jest_json_reports,
    module_entries,
    parse_jest_json_reports,
    parse_reports,
    preflight_task,
    publish_cases,
)
from autonomous_agent.toolchain import MAVEN, NODE
from tests.unit.test_test_preflight_runner import FakeAgent, _events, _run

# --- part 1: a module-like entry moves to the modules list ----------------------------------------


def _failing(*ids: str) -> list[FailingTest]:
    return [FailingTest(test=t, error="boom") for t in ids]


def test_module_entries_names_the_directories_among_the_refused(tmp_path: Path) -> None:
    (tmp_path / "mod-b").mkdir()
    (tmp_path / "svc" / "mod-c").mkdir(parents=True)
    dropped = [
        {"test": "mod-b (module did not compile; tests not run)", "why": "not a test id"},
        {"test": "`svc/mod-c/`: compilation failed", "why": "not a test id"},
        {"test": "mod-ghost (did not compile)", "why": "not a test id"},
        {"test": "FooTest#noPackage", "why": "no package"},
        {"test": "com.z.GhostTest#invented", "why": "in no report file"},
    ]
    rest, modules = module_entries(dropped, tmp_path)
    assert modules == ["mod-b", "svc/mod-c"]
    assert [(d["test"], d["why"]) for d in rest] == [
        ("mod-b (module did not compile; tests not run)", WHY_MODULE),
        ("`svc/mod-c/`: compilation failed", WHY_MODULE),
        ("mod-ghost (did not compile)", "not a test id"),
        ("FooTest#noPackage", "no package"),
        ("com.z.GhostTest#invented", "in no report file"),
    ]
    assert dropped[0]["why"] == "not a test id", "the input is not rewritten"


def test_exit_criteria_a_module_like_entry_moves_to_the_modules_list(tmp_path: Path) -> None:
    """The agent listed a module among `failures` and left
    `modules_not_compiling` empty - the baseline holds the module, and the trace says it moved."""
    ledger, workspace = _run(tmp_path)
    (workspace / "mod-b").mkdir()
    report = PreflightReport(
        command="make test",
        tests_passed=5,
        tests_failed=1,
        failures=_failing("com.x.FooTest#fails", "mod-b (module did not compile; tests not run)"),
    )
    baseline = asyncio.run(TestPreflight(FakeAgent(report), ledger).result())
    assert baseline is not None
    assert baseline.failed == ["com.x.FooTest#fails"], "a module is never a failing test"
    assert baseline.modules_not_compiling == ["mod-b"]
    assert "1 reported entry names a module" in baseline.note
    assert "reported ids dropped" not in baseline.note, "moved, not dropped"
    events = _events(ledger)
    moved = [e for e in events if e["phase"] == PHASE_MODULES_MOVED]
    assert len(moved) == 1 and moved[0]["modules"] == ["mod-b"]
    assert not [e for e in events if e["phase"] == PHASE_IDS_DROPPED]
    done = events[-1]
    assert done["phase"] == "done" and done["modules_not_compiling"] == ["mod-b"]
    assert done["reported_moved"] == 1 and done["reported_dropped"] == 0


def test_a_module_the_agent_named_already_is_kept_once_and_the_rest_still_drops(
    tmp_path: Path,
) -> None:
    ledger, workspace = _run(tmp_path)
    (workspace / "mod-b").mkdir()
    report = PreflightReport(
        command="make test",
        tests_passed=5,
        tests_failed=2,
        failures=_failing("mod-b (did not compile)", "mod-ghost (did not compile)"),
        modules_not_compiling=["mod-b/"],
    )
    baseline = asyncio.run(TestPreflight(FakeAgent(report), ledger).result())
    assert baseline is not None and baseline.modules_not_compiling == ["mod-b"]
    assert "1 reported ids dropped" in baseline.note
    events = _events(ledger)
    dropped = [e for e in events if e["phase"] == PHASE_IDS_DROPPED]
    assert dropped[0]["count"] == 1
    assert dropped[0]["dropped"] == [
        {"test": "mod-ghost (did not compile)", "why": "not a test id"}
    ]
    assert events[-1]["reported_moved"] == 1 and events[-1]["reported_dropped"] == 1


# --- part 2: a Node run writes a report file from the command line --------------------------------


def test_the_node_task_asks_for_a_report_file_and_the_maven_task_is_unchanged() -> None:
    assert NODE_REPORT_SENTENCE in NODE_PREFLIGHT_TASK
    assert preflight_task(NODE) == NODE_PREFLIGHT_TASK
    # the repository's own reporter script first, then the runner's own output - no dependency
    assert "`test:junit`" in NODE_REPORT_SENTENCE and "`test:xunit`" in NODE_REPORT_SENTENCE
    assert f"--json --outputFile={JEST_JSON_REPORT}" in NODE_REPORT_SENTENCE
    assert "--test-reporter=junit" in NODE_REPORT_SENTENCE
    assert NODE_REPORT_SENTENCE.index("test:junit") < NODE_REPORT_SENTENCE.index("--json")
    # the file is inside what an install writes, so it is in no patch and no tracked file changes
    assert JEST_JSON_REPORT.startswith("node_modules/")
    # the system prompt (cached, at its word cap) and the Maven task do not change with it
    assert NODE_REPORT_SENTENCE not in NODE_TEST_PREFLIGHT_PROMPT
    assert preflight_task(MAVEN) == PREFLIGHT_TASK and "jest" not in PREFLIGHT_TASK


def _jest_result(repo: Path, files: list[dict[str, object]]) -> Path:
    path = repo / JEST_JSON_REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"numTotalTests": 0, "testResults": files}))
    return path


def _assertion(status: str, title: str, *ancestors: str, message: str = "") -> dict[str, object]:
    return {
        "status": status,
        "title": title,
        "ancestorTitles": list(ancestors),
        "failureMessages": [message] if message else [],
    }


def test_parse_jest_json_reports_reads_each_repository_result(tmp_path: Path) -> None:
    _jest_result(
        tmp_path / "svc-a",
        [
            {
                "name": "/workspace/svc-a/test/unit/price.test.js",
                "status": "failed",
                "assertionResults": [
                    _assertion("passed", "adds", "price"),
                    _assertion(
                        "failed", "rounds, half up", "price", "edge", message="\n  expected 2\n at"
                    ),
                    _assertion("pending", "later", "price"),
                ],
            },
            {
                "name": "/workspace/svc-a/test/unit/broken.test.js",
                "status": "failed",
                "message": "Cannot find module 'x'\n  at ...",
                "assertionResults": [],
            },
        ],
    )
    _jest_result(
        tmp_path / "scratch" / "svc-b",
        [
            {
                "name": str(tmp_path / "scratch" / "svc-b" / "t" / "a.test.ts"),
                "status": "passed",
                "assertionResults": [_assertion("passed", "works")],
            }
        ],
    )
    cases = parse_jest_json_reports(tmp_path)
    assert {t: c.outcome for t, c in cases.items()} == {
        "svc-a::test/unit/price.test.js::price › adds": "pass",
        "svc-a::test/unit/price.test.js::price › edge › rounds half up": "fail",
        "svc-a::test/unit/broken.test.js::Test suite failed to run": "fail",
        "svc-b::t/a.test.ts::works": "pass",
    }
    assert cases["svc-a::test/unit/price.test.js::price › edge › rounds half up"].error == (
        "expected 2"
    )
    assert cases["svc-a::test/unit/broken.test.js::Test suite failed to run"].error == (
        "Cannot find module 'x'"
    )
    assert len(jest_json_reports(tmp_path)) == 2


def test_parse_jest_json_reports_skips_a_stale_or_broken_file(tmp_path: Path) -> None:
    stale = _jest_result(
        tmp_path / "svc-a",
        [{"name": "a.test.js", "assertionResults": [_assertion("passed", "old")]}],
    )
    os.utime(stale, (1_000.0, 1_000.0))
    (tmp_path / "svc-b" / "node_modules").mkdir(parents=True)
    (tmp_path / "svc-b" / JEST_JSON_REPORT).write_text("{not json")
    _jest_result(tmp_path / "svc-c", [{"name": "c.test.js"}, "nonsense"])  # type: ignore[list-item]
    assert parse_jest_json_reports(tmp_path, newer_than=2_000.0) == {}
    assert jest_json_reports(tmp_path, newer_than=2_000.0) == [
        tmp_path / "svc-b" / JEST_JSON_REPORT,
        tmp_path / "svc-c" / JEST_JSON_REPORT,
    ]
    assert parse_jest_json_reports(tmp_path / "absent") == {}


def test_a_junit_file_speaks_for_its_repository_before_the_json_result(tmp_path: Path) -> None:
    """One id shape per repository: where a JUnit file was written the JSON result is not read."""
    results = tmp_path / "svc-a" / "test" / "results"
    results.mkdir(parents=True)
    (results / "junit.xml").write_text(
        '<testsuites><testsuite name="s"><testcase classname="price" name="adds"/>'
        "</testsuite></testsuites>"
    )
    for repo in ("svc-a", "svc-b"):
        _jest_result(
            tmp_path / repo,
            [{"name": "t/a.test.js", "assertionResults": [_assertion("failed", "x", message="m")]}],
        )
    cases = parse_reports(tmp_path, NODE)
    assert sorted(cases) == ["svc-a::price::adds", "svc-b::t/a.test.js::x"]
    assert parse_reports(tmp_path, MAVEN) == {}, "the Maven read is surefire's alone"


def test_exit_criteria_a_node_run_without_a_junit_file_is_parsed_from_its_json_result(
    tmp_path: Path,
) -> None:
    """The repository's reporter wrote nothing, the run was asked for the
    runner's JSON result - the session publishes parsed cases and says how many such files it read.
    """
    tree = tmp_path / "tree"
    _jest_result(
        tree / "svc-a",
        [
            {
                "name": "/workspace/svc-a/test/unit/price.test.js",
                "assertionResults": [
                    _assertion("passed", "adds"),
                    _assertion("failed", "rounds", message="expected 2"),
                ],
            }
        ],
    )
    record = publish_cases(tmp_path / "agent", tree, NODE)
    assert record == {"total": 2, "failed": 1, "published": True, "jest_json_files": 1}
    assert "jest_json_files" not in publish_cases(tmp_path / "agent-m", tree, MAVEN)
