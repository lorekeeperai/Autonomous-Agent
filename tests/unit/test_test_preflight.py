"""Settings and contracts for the test-repair policy.

The pure core: the two settings, the three contract fields, the surefire parser, the class-under-test
mapping and the classification every reader applies — the Executer node inside the product and the
benchmark harness over its gate — so one test id lands in one class wherever it is read. No Bedrock, no
docker: files under `tmp_path` and pure functions.
"""

from __future__ import annotations

import os
import subprocess
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import (
    DEFAULT_TEST_PREFLIGHT,
    MAVEN_CACHE_DIR_ENV,
    TEST_PREFLIGHT_ENV,
    Settings,
)
from autonomous_agent.contracts import (
    Implementation,
    IntegrationReport,
    RepairedTest,
    Verification,
)
from autonomous_agent.nodes.diff import changed_paths
from autonomous_agent.nodes.test_preflight import (
    BASELINE_PAGE,
    PREFLIGHT_MARK,
    REPAIRED_MARK,
    TEST_REPAIRS_KEY,
    Baseline,
    FailingTest,
    PreflightReport,
    _repo_of,
    baseline_block,
    baseline_page,
    classes_under_test,
    classify_after_build,
    classify_repairs,
    own_file_of,
    parse_reports,
    parse_surefire,
    preflight_line,
)
from autonomous_agent.toolchain import MAVEN, NODE

BASE = {"LOREKEEPER_PYTHON": "/tmp/py"}

_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="{cls}" tests="{n}">
{cases}
</testsuite>
"""


def _write_report(module: Path, cls: str, cases: dict[str, tuple[str, str]]) -> Path:
    """A surefire report the way maven writes one: `cases` = name -> (outcome, message)."""
    out = module / "target" / "surefire-reports"
    out.mkdir(parents=True, exist_ok=True)
    body = []
    for name, (outcome, message) in cases.items():
        if outcome == "pass":
            body.append(f'  <testcase classname="{cls}" name="{name}"/>')
        elif outcome == "fail":
            body.append(
                f'  <testcase classname="{cls}" name="{name}"><failure message="{message}">'
                f"{message}\n\tat x.y.z</failure></testcase>"
            )
        else:
            body.append(
                f'  <testcase classname="{cls}" name="{name}"><error type="E">'
                f"{message}\n\tat x.y.z</error></testcase>"
            )
    path = out / f"TEST-{cls}.xml"
    path.write_text(_REPORT.format(cls=cls, n=len(cases), cases="\n".join(body)))
    return path


# --- settings -------------------------------------------------------------------------------------


def test_settings_resolve_the_switch_and_the_cache_dir(tmp_path: Path) -> None:
    assert DEFAULT_TEST_PREFLIGHT is True
    s = Settings.from_env(BASE)
    assert s.test_preflight is True and s.maven_cache_dir is None
    assert Settings.from_env({**BASE, TEST_PREFLIGHT_ENV: "false"}).test_preflight is False
    with pytest.raises(ValueError, match=TEST_PREFLIGHT_ENV):
        Settings.from_env({**BASE, TEST_PREFLIGHT_ENV: "flase"})
    config = tmp_path / "aa.toml"
    config.write_text('test_preflight = false\nmaven_cache_dir = "/srv/cache/m2"\n')
    from_file = Settings.from_env({**BASE, "AA_CONFIG": str(config)})
    assert from_file.test_preflight is False
    assert from_file.maven_cache_dir == Path("/srv/cache/m2")
    # Environment over file, for both.
    both = Settings.from_env(
        {**BASE, "AA_CONFIG": str(config), TEST_PREFLIGHT_ENV: "true", MAVEN_CACHE_DIR_ENV: "/x/m2"}
    )
    assert both.test_preflight is True and both.maven_cache_dir == Path("/x/m2")
    # An empty value is absent, not a directory named "".
    assert Settings.from_env({**BASE, MAVEN_CACHE_DIR_ENV: ""}).maven_cache_dir is None
    config.write_text("maven_cache_dir = true\n")
    with pytest.raises(ValueError, match="maven_cache_dir"):
        Settings.from_env({**BASE, "AA_CONFIG": str(config)})


def test_the_example_config_documents_both_keys() -> None:
    text = (Path(__file__).resolve().parents[2] / "autonomous_agent.example.toml").read_text()
    assert "#   test_preflight = true" in text and TEST_PREFLIGHT_ENV in text
    assert "maven_cache_dir" in text and MAVEN_CACHE_DIR_ENV in text


# --- contracts ------------------------------------------------------------------------------------


def test_contract_fields_default_empty() -> None:
    impl = Implementation(requirement_ids=["1"], tests_added=["t"], test_command="mvn test")
    assert impl.repaired_tests == []
    impl = Implementation.model_validate(
        {
            "requirement_ids": ["1"],
            "tests_added": ["t"],
            "test_command": "mvn test",
            "repaired_tests": None,
        }
    )
    assert impl.repaired_tests == [], "None reads as [] — the schema Strands advertises is nullable"
    impl = Implementation.model_validate(
        {
            "requirement_ids": ["1"],
            "tests_added": ["t"],
            "test_command": "mvn test",
            "repaired_tests": [
                {"test": "a.FooTest#m", "related_file": "a/Foo.java", "reason": "new limit"}
            ],
        }
    )
    assert impl.repaired_tests == [
        RepairedTest(test="a.FooTest#m", related_file="a/Foo.java", reason="new limit")
    ]
    report = IntegrationReport(
        build_ok=True, tests_passed=1, tests_failed=0, status_markdown="ok", failures=None
    )
    assert report.baseline_failing == [] and report.repaired_tests == []
    report = IntegrationReport.model_validate(
        {
            "build_ok": True,
            "tests_passed": 1,
            "tests_failed": 0,
            "status_markdown": "ok",
            "baseline_failing": None,
            "repaired_tests": ["a.FooTest#m"],
        }
    )
    assert report.baseline_failing == [] and report.repaired_tests == ["a.FooTest#m"]
    preflight = PreflightReport(
        command="mvn -B test",
        tests_passed=3,
        tests_failed=1,
        failures=[FailingTest(test="a.FooTest#m", error="expected 1 but was 2")],
    )
    assert preflight.did_not_finish is None
    assert (
        PreflightReport.model_validate(
            {"command": "c", "tests_passed": 0, "tests_failed": 0, "failures": None}
        ).failures
        == []
    )


# --- surefire -------------------------------------------------------------------------------------


def test_parse_surefire_reads_outcomes_and_first_failure_lines(tmp_path: Path) -> None:
    _write_report(
        tmp_path / "ts-a",
        "com.x.FooTest",
        {
            "passes": ("pass", ""),
            "fails": ("fail", "expected 1 but was 2"),
            "errs": ("error", "NPE"),
        },
    )
    # A nested module (a reactor two levels deep) is found too — the gate's `*/target` glob is not
    # deep enough for every corpus.
    _write_report(tmp_path / "svc" / "ts-b", "com.y.BarTest", {"ok": ("pass", "")})
    cases = parse_surefire(tmp_path)
    assert {t: c.outcome for t, c in cases.items()} == {
        "com.x.FooTest#passes": "pass",
        "com.x.FooTest#fails": "fail",
        "com.x.FooTest#errs": "fail",
        "com.y.BarTest#ok": "pass",
    }
    assert cases["com.x.FooTest#fails"].error == "expected 1 but was 2"
    assert cases["com.x.FooTest#errs"].error == "NPE", "an <error> reads its first line too"
    assert cases["com.x.FooTest#passes"].error == ""
    # `newer_than` keeps only reports written after the instant — the final build's, not the
    # preflight's leftovers.
    old = tmp_path / "ts-a" / "target" / "surefire-reports" / "TEST-com.x.FooTest.xml"
    then = time.time() - 600
    os.utime(old, (then, then))
    later = parse_surefire(tmp_path, newer_than=time.time() - 60)
    assert set(later) == {"com.y.BarTest#ok"}


def test_a_malformed_report_is_skipped_not_fatal(tmp_path: Path) -> None:
    out = tmp_path / "m" / "target" / "surefire-reports"
    out.mkdir(parents=True)
    (out / "TEST-broken.xml").write_text("<testsuite><testcase")
    _write_report(tmp_path / "m2", "C", {"a": ("pass", "")})
    assert set(parse_surefire(tmp_path)) == {"C#a"}


# --- the mapping and the classification -----------------------------------------------------------


def test_class_under_test_mapping() -> None:
    assert own_file_of("com.x.contacts.ContactServiceTest#limit") == (
        "com/x/contacts/ContactServiceTest"
    )
    assert own_file_of("com.x.Outer$InnerTest#m") == "com/x/Outer", "an inner class is its file"
    assert classes_under_test("com.x.contacts.ContactServiceTest#limit") == [
        "com/x/contacts/ContactService"
    ]
    assert classes_under_test("com.x.FooServiceTests#m") == ["com/x/FooService"]
    assert classes_under_test("com.x.FooServiceIT#m") == ["com/x/FooService"]
    assert classes_under_test("com.x.FooServiceTestCase#m") == ["com/x/FooService"]
    assert classes_under_test("com.x.TestFooService#m") == ["com/x/FooService"]
    assert classes_under_test("com.x.Weird#m") == [], "no test suffix or prefix: nothing to map"
    # A parameterised method keeps its class.
    assert classes_under_test("com.x.FooTest#m[1]") == ["com/x/Foo"]


def test_classify_repairs_reads_t1807s_shape() -> None:
    """Seventeen baseline failures in `ts-contacts-service`: two cover the class the job changed, fifteen
    were repaired by editing their own test files."""
    related = [f"com.ts.contacts.ContactServiceTest#m{i}" for i in range(2)]
    unrelated = [f"com.ts.contacts.AccountControllerTest#m{i}" for i in range(15)]
    changed = [
        "ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
        "ts-contacts-service/src/test/java/com/ts/contacts/AccountControllerTest.java",
        "ts-contacts-service/src/test/java/com/ts/contacts/ContactServiceTest.java",
    ]
    verdict = classify_repairs(related + unrelated, changed, declared=())
    assert verdict.related == sorted(related)
    assert verdict.unrelated == sorted(unrelated)
    assert verdict.incidental == [] and verdict.build_files == []
    # A test whose own file was edited AND whose class under test is in the change is related: the
    # change to the class may need the test to move with it.
    assert "com.ts.contacts.ContactServiceTest#m0" in verdict.related
    # Neither file in the change: incidental — and a changed build file is named beside it.
    verdict = classify_repairs(
        ["com.ts.contacts.OtherTest#m"],
        ["ts-contacts-service/pom.xml", "ts-contacts-service/src/main/java/com/ts/X.java"],
        declared=(),
    )
    assert verdict.incidental == ["com.ts.contacts.OtherTest#m"]
    assert verdict.build_files == ["ts-contacts-service/pom.xml"]
    # A declaration relates a test to a file the mapping cannot see - only when that file is in
    # the change; a declaration naming an untouched file does not launder an unrelated repair.
    declared = [
        RepairedTest(
            test="com.ts.contacts.AccountControllerTest#m0",
            related_file="ts-contacts-service/src/main/java/com/ts/contacts/ContactService.java",
            reason="exercises the new limit",
        ),
        RepairedTest(
            test="com.ts.contacts.AccountControllerTest#m1",
            related_file="ts-contacts-service/src/main/java/com/ts/Untouched.java",
            reason="claimed",
        ),
    ]
    verdict = classify_repairs(unrelated[:2], changed, declared=declared)
    assert verdict.related == ["com.ts.contacts.AccountControllerTest#m0"]
    assert verdict.unrelated == ["com.ts.contacts.AccountControllerTest#m1"]
    assert verdict.declared == [d.model_dump() for d in declared]
    # Deduplicated, sorted, and a Kotlin class under test counts.
    verdict = classify_repairs(
        ["a.FooTest#m", "a.FooTest#m"], ["svc/src/main/kotlin/a/Foo.kt"], declared=()
    )
    assert verdict.related == ["a.FooTest#m"] and verdict.as_dict()["unrelated"] == []
    # A declared repair given as a dict (the ledger's shape) reads the same.
    verdict = classify_repairs(
        ["a.BarTest#m"],
        ["svc/src/main/java/a/Baz.java"],
        declared=[{"test": "a.BarTest#m", "related_file": "svc/src/main/java/a/Baz.java"}],
    )
    assert verdict.related == ["a.BarTest#m"]


# --- the page, the line and the block --------------------------------------------------------------


def _baseline() -> Baseline:
    return Baseline(
        failed=["com.x.FooTest#fails", "com.x.FooTest#errs"],
        errors={"com.x.FooTest#fails": "expected 1 but was 2", "com.x.FooTest#errs": "NPE"},
        tests_total=4,
        command="mvn -B -fae test",
        source="surefire",
        elapsed_s=12.5,
    )


def test_the_page_the_line_and_the_block() -> None:
    assert BASELINE_PAGE == "baseline_tests.md"
    assert PREFLIGHT_MARK == "PREFLIGHT_FAILED_TESTS:" and REPAIRED_MARK == "REPAIRED_TEST:"
    line = preflight_line(["b.T#y", "a.T#x"])
    assert line == "PREFLIGHT_FAILED_TESTS: 2 — a.T#x, b.T#y", "sorted, counted, one line"
    assert preflight_line([]) == "PREFLIGHT_FAILED_TESTS: 0 — none"
    b = _baseline()
    assert (
        b.preflight_line() == "PREFLIGHT_FAILED_TESTS: 2 — com.x.FooTest#errs, com.x.FooTest#fails"
    )
    page = baseline_page(b)
    assert page.startswith("# Pre-existing failing tests (preflight)")
    assert b.preflight_line() in page
    assert "- `com.x.FooTest#fails` — expected 1 but was 2" in page
    assert "mvn -B -fae test" in page and "surefire" in page and "4" in page
    block = baseline_block(b)
    assert set(block) == {"text"}
    text = block["text"]
    assert text.startswith("## Pre-existing failing tests (preflight)")
    assert b.preflight_line() in text and "`com.x.FooTest#errs`" in text
    assert "directly covers a file" in text and REPAIRED_MARK not in text
    assert f"shared/{BASELINE_PAGE}" in text and "repaired_tests" in text
    executer = baseline_block(b, audience="integration")["text"]
    assert "baseline_failing" in executer and "repaired_tests" in executer
    # The integration pass may repair a *related* pre-existing failure, never an
    # unrelated one.
    assert "never repair, delete, disable or skip an unrelated one" in executer
    # Round trip through the ledger's JSON shape.
    assert Baseline.from_dict(b.as_dict()) == b
    empty = Baseline.from_dict({})
    assert empty.failed == [] and empty.source == "none"
    assert "no test failed" in baseline_page(Baseline(failed=[], source="surefire")).lower()


# --- the workspace's changed paths ----------------------------------------------------------------


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_changed_paths_lists_tracked_and_untracked(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@example.com")
    _git(ws, "config", "user.name", "t")
    (ws / "src").mkdir()
    (ws / "src" / "A.java").write_text("a")
    (ws / "src" / "B.java").write_text("b")
    _git(ws, "add", ".")
    _git(ws, "commit", "-q", "-m", "pin")
    (ws / "src" / "A.java").write_text("a2")  # modified
    (ws / "src" / "C.java").write_text("c")  # untracked
    (ws / "target").mkdir()
    (ws / ".gitignore").write_text("target/\n")
    (ws / "target" / "x.class").write_text("x")
    paths = changed_paths(ws)
    assert "src/A.java" in paths and "src/C.java" in paths and ".gitignore" in paths
    assert (
        "src/B.java" not in paths and "target/x.class" not in paths
    ), "ignored output is not a change"
    # A workspace that is not a checkout: every file is this run's work.
    plain = tmp_path / "plain"
    (plain / "d").mkdir(parents=True)
    (plain / "d" / "f.py").write_text("x")
    assert changed_paths(plain) == ["d/f.py"]
    assert changed_paths(tmp_path / "absent") == []


# --- parse_reports: the toolchain's reports --------------------------------------------------------

#: tap-xunit's shape (`npx tape … | tap-xunit > test/results/xunit.xml`): no `classname`, the
#: `testsuite@name` is the test file, names carry tape's `#N` prefix.
_TAP_XUNIT = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="test/unit/handlers.test.js" tests="3" failures="1" skipped="1">
    <testcase name="#1 returns 200"/>
    <testcase name="#2 rejects | a, b"><failure message="expected 1 to equal 2">expected 1 to equal 2
    at Test.assert (node_modules/tape/lib/test.js:1)</failure></testcase>
    <testcase name="#3 later"><skipped/></testcase>
  </testsuite>
</testsuites>
"""

#: jest-junit's shape: `classname` is the describe path, `name` the full title, a `<failure>` whose
#: text (no `message`) starts with the assertion line.
_JEST_JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="jest tests" tests="2" failures="1">
  <testsuite name="routes" tests="2" failures="1">
    <testcase classname="routes GET /health" name="routes GET /health answers 200" time="0.01"/>
    <testcase classname="routes POST /quotes" name="routes POST /quotes rejects an empty body">
      <failure>Error: expect(received).toBe(expected)

Expected: 400
Received: 500
    at Object.&lt;anonymous&gt; (test/unit/routes.test.js:12:5)</failure>
    </testcase>
  </testsuite>
</testsuites>
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _run_ledger(tmp_path: Path, workspace_name: str = "workspace") -> dict[str, Any]:
    """A ledger with a real run directory (so the trace is a real file) and a named workspace."""
    run_dir = tmp_path / "runs" / "r1"
    ws = run_dir / workspace_name
    ws.mkdir(parents=True)
    return {"run_id": "r1", "run_dir": str(run_dir), "workspace": str(ws), "implement_code": True}


def test_parse_reports_maven_is_parse_surefire(tmp_path: Path) -> None:
    _write_report(
        tmp_path / "ts-a", "com.x.FooTest", {"passes": ("pass", ""), "fails": ("fail", "boom")}
    )
    _write_report(tmp_path / "svc" / "ts-b", "com.y.BarTest", {"ok": ("pass", "")})
    assert parse_reports(tmp_path, MAVEN) == parse_surefire(tmp_path)
    assert set(parse_reports(tmp_path, MAVEN)) == {
        "com.x.FooTest#passes",
        "com.x.FooTest#fails",
        "com.y.BarTest#ok",
    }
    assert parse_reports(tmp_path, MAVEN)["com.x.FooTest#fails"].error == "boom"
    # With `newer_than` too: the aged report drops out of both.
    old = tmp_path / "ts-a" / "target" / "surefire-reports" / "TEST-com.x.FooTest.xml"
    then = time.time() - 600
    os.utime(old, (then, then))
    cutoff = time.time() - 60
    assert parse_reports(tmp_path, MAVEN, newer_than=cutoff) == parse_surefire(
        tmp_path, newer_than=cutoff
    )
    assert set(parse_reports(tmp_path, MAVEN, newer_than=cutoff)) == {"com.y.BarTest#ok"}
    # A Node workspace holds no surefire report: the Maven read sees nothing there.
    ws = tmp_path / "node"
    _write(ws / "test" / "results" / "xunit.xml", _TAP_XUNIT)
    assert parse_reports(ws, MAVEN) == {}
    assert parse_reports(tmp_path / "absent", MAVEN) == {} == parse_surefire(tmp_path / "absent")


def test_parse_reports_node_reads_junit_under_the_globs_with_repository_ids(tmp_path: Path) -> None:
    # The workspace is arm X's trial root: the start repository is the
    # directory named after it, the peers' clones sit under `scratch/<repo>/` beside it.
    ws = tmp_path / "wt-x-1"
    xunit = _write(ws / "central-ledger" / "test" / "results" / "xunit.xml", _TAP_XUNIT)
    _write(ws / "scratch" / "ml-api-adapter" / "junit.xml", _JEST_JUNIT)
    # Neither `classname` nor a named `testsuite`: the suite is the report's stem.
    _write(
        ws / "scratch" / "quoting-service" / "xunit-plain.xml",
        '<testsuite><testcase name="bare"/></testsuite>',
    )
    # Never read: a vendored package's fixture, and a malformed file (skipped, not fatal).
    _write(ws / "scratch" / "x" / "node_modules" / "pkg" / "junit.xml", _JEST_JUNIT)
    _write(ws / "scratch" / "y" / "test" / "results" / "xunit.xml", "<testsuite><testcase")
    cases = parse_reports(ws, NODE)
    assert {t: c.outcome for t, c in cases.items()} == {
        "central-ledger::test/unit/handlers.test.js::1 returns 200": "pass",
        "central-ledger::test/unit/handlers.test.js::2 rejects a b": "fail",
        "ml-api-adapter::routes GET /health::routes GET /health answers 200": "pass",
        "ml-api-adapter::routes POST /quotes::routes POST /quotes rejects an empty body": "fail",
        "quoting-service::xunit-plain::bare": "pass",
    }
    assert all(c.test == t for t, c in cases.items())
    assert (
        cases["central-ledger::test/unit/handlers.test.js::2 rejects a b"].error
        == "expected 1 to equal 2"
    )
    assert (
        cases[
            "ml-api-adapter::routes POST /quotes::routes POST /quotes rejects an empty body"
        ].error
        == "Error: expect(received).toBe(expected)"
    )
    assert cases["central-ledger::test/unit/handlers.test.js::1 returns 200"].error == ""
    # The two shapes never meet: every Node id carries `::` and no `#`, and the Maven read is empty.
    assert all("::" in t and "#" not in t for t in cases)
    assert parse_reports(ws, MAVEN) == {}
    # `newer_than` filters by mtime, as surefire's read does.
    then = time.time() - 600
    os.utime(xunit, (then, then))
    later = parse_reports(ws, NODE, newer_than=time.time() - 60)
    assert {t.split("::")[0] for t in later} == {"ml-api-adapter", "quoting-service"}
    assert parse_reports(tmp_path / "absent", NODE) == {}


def test_the_repository_of_a_report_is_its_top_level_directory_under_the_workspace(
    tmp_path: Path,
) -> None:
    """Arm X's workspace is the trial root - `<start_repo>/` and
    `scratch/<repo>/` side by side - so a report's repository is the first path segment under the
    workspace: `scratch/<repo>/...` -> `<repo>`, `<start_repo>/...` -> `<start_repo>`; only a report at
    the workspace root itself falls back to the workspace's name."""
    ws = tmp_path / "wt-x-1"
    ws.mkdir()
    assert (
        _repo_of(ws, ws / "central-ledger" / "test" / "results" / "xunit.xml") == "central-ledger"
    )
    assert _repo_of(ws, ws / "central-ledger" / "junit.xml") == "central-ledger"
    assert (
        _repo_of(ws, ws / "scratch" / "ml-api-adapter" / "test" / "results" / "xunit.xml")
        == "ml-api-adapter"
    )
    assert _repo_of(ws, ws / "scratch" / "ml-api-adapter" / "junit.xml") == "ml-api-adapter"
    assert _repo_of(ws, ws / "junit.xml") == "wt-x-1", "no directory above it: the workspace's name"
    # A report directly under `scratch/` sits in no repository: the directory it sits in, never a peer's.
    assert _repo_of(ws, ws / "scratch" / "junit.xml") == "scratch"
    # Through `parse_reports`: each report carries its own repository's name.
    _write(ws / "central-ledger" / "test" / "results" / "xunit.xml", _TAP_XUNIT)
    _write(ws / "scratch" / "ml-api-adapter" / "junit.xml", _JEST_JUNIT)
    _write(ws / "junit.xml", '<testsuite><testcase name="root"/></testsuite>')
    cases = parse_reports(ws, NODE)
    assert {t.split("::")[0] for t in cases} == {"central-ledger", "ml-api-adapter", "wt-x-1"}
    assert "central-ledger::test/unit/handlers.test.js::1 returns 200" in cases
    assert "wt-x-1::junit::root" in cases


def test_baseline_accepts_the_junit_source_and_classify_records_it(tmp_path: Path) -> None:
    b = Baseline.from_dict({"source": "junit", "failed": ["a::s::t"]})
    assert b.source == "junit" and Baseline.from_dict(b.as_dict()) == b
    assert Baseline.from_dict({"source": "bogus"}).source == "none"
    assert "Source: junit" in baseline_page(b)
    # Node: the pass's build wrote JUnit under `scratch/a`; t1 passes now, t2 still fails.
    ledger = _run_ledger(tmp_path, "central-ledger")
    ws = Path(ledger["workspace"])
    _write(
        ws / "scratch" / "a" / "test" / "results" / "xunit.xml",
        '<testsuite name="test/unit/h.test.js"><testcase name="#1 t1"/>'
        '<testcase name="#2 t2"><failure message="still broken">still broken</failure></testcase>'
        "</testsuite>",
    )
    t1, t2 = "a::test/unit/h.test.js::1 t1", "a::test/unit/h.test.js::2 t2"
    baseline = Baseline(failed=[t1, t2], source="junit")
    result = SimpleNamespace(
        structured_output=IntegrationReport(
            build_ok=True, tests_passed=1, tests_failed=1, status_markdown="x"
        )
    )
    verdict = classify_after_build(
        ledger, baseline, result, newer_than=None, parse=partial(parse_reports, toolchain=NODE)
    )
    assert verdict is not None
    record = ledger[TEST_REPAIRS_KEY]
    assert record["source"] == "junit"
    assert record["repaired"] == 1 and record["baseline_failing_now"] == [t2]
    assert sorted(record["related"] + record["unrelated"] + record["incidental"]) == [t1]
    # Maven on the same call keeps `surefire` - by default and through `parse_reports`.
    ledger2 = _run_ledger(tmp_path / "m")
    _write_report(
        Path(ledger2["workspace"]) / "svc",
        "com.x.FooTest",
        {"a": ("pass", ""), "b": ("fail", "boom")},
    )
    baseline2 = Baseline(failed=["com.x.FooTest#a", "com.x.FooTest#b"], source="surefire")
    for parse in (parse_surefire, partial(parse_reports, toolchain=MAVEN)):
        classify_after_build(ledger2, baseline2, result, newer_than=None, parse=parse)
        assert ledger2[TEST_REPAIRS_KEY]["source"] == "surefire"
        assert ledger2[TEST_REPAIRS_KEY]["baseline_failing_now"] == ["com.x.FooTest#b"]
    # No report on disk at all: the integration report's word, whichever toolchain.
    ledger3 = _run_ledger(tmp_path / "n")
    classify_after_build(
        ledger3, baseline, result, newer_than=None, parse=partial(parse_reports, toolchain=NODE)
    )
    assert ledger3[TEST_REPAIRS_KEY]["source"] == "report"


def test_verification_descriptions_are_toolchain_neutral() -> None:
    fields = Verification.model_fields
    # `built` is the bounded wording - "under your own build", whatever the
    # toolchain; `module_scope` names the modules or repositories.
    for name, phrase in (
        ("built", "under your own build"),
        ("module_scope", "modules or repositories your test command named"),
    ):
        description = fields[name].description or ""
        assert phrase in description, name
        assert "mvn" not in description, name
    assert (fields["built"].description or "").endswith(
        "false when that build failed; null when you ran no build."
    )
    assert (
        fields["module_scope"].description
        == "The modules or repositories your test command named, as you named them."
    )
