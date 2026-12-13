"""A failing test of a repository the preflight never measured is `no baseline`, not `new`.

The baseline records the repositories it holds a test report for; the classification files a
failure outside them apart, the headline counts it apart and the status page names the
repositories. A repository with a baseline is classified as before.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.harness.abx_flow import _TESTS_FAILED, _TESTS_PASSED
from autonomous_agent.nodes import test_preflight
from autonomous_agent.nodes.terminal import build_headline, failed_tests_cell
from autonomous_agent.nodes.test_preflight import (
    BASELINE_CASES_FILE,
    BASELINE_KEY,
    FAILING_NEW_KEY,
    NO_BASELINE_KEY,
    NO_BASELINE_REPOSITORIES_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    PreflightReport,
    SurefireCase,
    classify_after_build,
    measured_repositories,
    parse_surefire,
    publish_cases,
    read_repositories,
)
from autonomous_agent.toolchain import MAVEN

OLD = "billing-service::suite::was red before"
FRESH = "billing-service::suite::broke now"
UNMEASURED = "orders::suite::fails in a later clone"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run_dir = tmp_path / "runs" / "r1"
    workspace = run_dir / "workspace"
    (workspace / "billing-service").mkdir(parents=True)
    (workspace / "billing-service" / "a.txt").write_text("a\n", encoding="utf-8")
    _git(workspace, "init", "-q")
    _git(workspace, "add", "-A")
    _git(workspace, "-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "-q", "-m", "base")
    (run_dir / "shared").mkdir()
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "shared": str(run_dir / "shared"),
        "workspace": str(workspace),
        "implement_code": True,
    }


def _report(**fields: Any) -> SimpleNamespace:
    model = IntegrationReport(
        build_ok=False,
        compiled=True,
        workspace_present=True,
        tests_passed=10,
        tests_failed=fields.pop("tests_failed", 3),
        status_markdown="x",
        **fields,
    )
    return SimpleNamespace(structured_output=model)


def _cases(*failing: str) -> dict[str, SurefireCase]:
    cases = {t: SurefireCase(t, "fail", "boom") for t in failing}
    cases["billing-service::suite::green"] = SurefireCase("billing-service::suite::green", "pass")
    return cases


def _classify(
    ledger: dict[str, Any], baseline: Baseline, cases: dict[str, SurefireCase], **report: Any
) -> dict[str, Any]:
    classify_after_build(
        ledger,
        baseline,
        _report(**report),
        newer_than=None,
        parse=lambda *_a, **_k: cases,
    )
    return ledger[TEST_REPAIRS_KEY]


def _surefire(workspace: Path, relative: str, classname: str, *, fails: bool) -> Path:
    path = workspace / relative / "target" / "surefire-reports" / f"TEST-{classname}.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = '<failure message="boom"/>' if fails else ""
    path.write_text(
        f'<testsuite><testcase classname="{classname}" name="one">{body}</testcase></testsuite>',
        encoding="utf-8",
    )
    return path


# --- what the preflight measured ------------------------------------------------------------------


def test_the_baseline_records_the_repositories_it_holds_a_report_for(tmp_path: Path) -> None:
    _surefire(tmp_path, "billing-service/core", "pkg.AlphaTest", fails=False)
    _surefire(tmp_path, "scratch/orders", "pkg.BetaTest", fails=True)
    cases = parse_surefire(tmp_path)
    assert measured_repositories(tmp_path, cases) == ["billing-service", "orders"]
    # The Node id names its repository itself.
    assert measured_repositories(tmp_path / "absent", _cases(OLD)) == ["billing-service"]
    # Ids that name no repository and no report file behind them: not known, never an empty set.
    assert measured_repositories(tmp_path / "absent", cases) is None
    assert measured_repositories(tmp_path, {}) is None


def test_the_baseline_record_round_trips_the_repositories() -> None:
    baseline = Baseline(failed=[OLD], source="junit", repositories=["billing-service"])
    assert baseline.as_dict()["repositories"] == ["billing-service"]
    assert Baseline.from_dict(baseline.as_dict()).repositories == ["billing-service"]
    # A record without them reads as not known, and is written as it always was.
    plain = Baseline(failed=[OLD], source="junit")
    assert "repositories" not in plain.as_dict()
    assert Baseline.from_dict({"failed": [OLD]}).repositories is None


def test_the_preflight_writes_the_repositories_into_the_ledger(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    workspace = Path(ledger["workspace"])

    class Agent:
        async def invoke_async(self, *_a: Any, **_k: Any) -> Any:
            _surefire(workspace, "billing-service", "pkg.AlphaTest", fails=True)
            return SimpleNamespace(
                structured_output=PreflightReport(command="build test", tests_failed=1)
            )

    runner = test_preflight.TestPreflight(Agent(), ledger, workspace=workspace)
    baseline = asyncio.run(runner._measure())
    assert baseline is not None and baseline.failed == ["pkg.AlphaTest#one"]
    assert baseline.repositories == ["billing-service"]
    assert ledger[BASELINE_KEY]["repositories"] == ["billing-service"]


def test_a_session_publishes_the_repositories_beside_its_cases(tmp_path: Path) -> None:
    workspace, agent_dir = tmp_path / "ws", tmp_path / "agent"
    _surefire(workspace, "billing-service", "pkg.AlphaTest", fails=True)
    assert publish_cases(agent_dir, workspace, MAVEN)["published"] is True
    path = agent_dir / BASELINE_CASES_FILE
    assert read_repositories(path) == ["billing-service"]
    # A file written before the list existed, an absent one: not known.
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["repositories"]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert read_repositories(path) is None
    assert read_repositories(tmp_path / "absent.json") is None


# --- the classification ---------------------------------------------------------------------------


def test_a_failure_of_an_unmeasured_repository_is_no_baseline(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    baseline = Baseline(failed=[OLD], source="junit", repositories=["billing-service"])
    record = _classify(ledger, baseline, _cases(OLD, FRESH, UNMEASURED))
    assert record["baseline_failing_now"] == [OLD]
    assert record[NO_BASELINE_KEY] == [UNMEASURED]
    assert record[NO_BASELINE_REPOSITORIES_KEY] == ["orders"]
    # The list of what fails now and did not at the baseline keeps every such test: the class
    # is carried beside it.
    assert record[FAILING_NEW_KEY] == sorted([FRESH, UNMEASURED])
    events = [
        json.loads(line)
        for line in (Path(ledger["run_dir"]) / "trace.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    event = next(e for e in reversed(events) if e.get("node") == "test_repairs")
    assert event[NO_BASELINE_KEY] == [UNMEASURED]


def test_a_surefire_failure_is_placed_by_its_report_file(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    workspace = Path(ledger["workspace"])
    _surefire(workspace, "billing-service", "pkg.AlphaTest", fails=True)
    _surefire(workspace, "scratch/orders", "pkg.BetaTest", fails=True)
    baseline = Baseline(failed=[], source="surefire", repositories=["billing-service"])
    classify_after_build(ledger, baseline, _report(), newer_than=None)
    record = ledger[TEST_REPAIRS_KEY]
    assert record[FAILING_NEW_KEY] == ["pkg.AlphaTest#one", "pkg.BetaTest#one"]
    assert record[NO_BASELINE_KEY] == ["pkg.BetaTest#one"]
    assert record[NO_BASELINE_REPOSITORIES_KEY] == ["orders"]


def test_a_reported_failure_line_is_placed_by_its_leading_id(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    baseline = Baseline(failed=[OLD], source="junit", repositories=["billing-service"])
    record = _classify(
        ledger,
        baseline,
        {},
        failures=[f"{UNMEASURED} - TypeError", f"{FRESH} - expected 1"],
        baseline_failing=[OLD],
    )
    assert record["source"] == "report"
    assert record[NO_BASELINE_KEY] == [f"{UNMEASURED} - TypeError"]
    assert record[NO_BASELINE_REPOSITORIES_KEY] == ["orders"]


def test_a_repository_with_a_baseline_keeps_its_record(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    cases = _cases(OLD, FRESH)
    known = _classify(
        ledger, Baseline(failed=[OLD], source="junit", repositories=["billing-service"]), cases
    )
    before = _classify(ledger, Baseline(failed=[OLD], source="junit"), cases)
    assert NO_BASELINE_KEY not in known and NO_BASELINE_REPOSITORIES_KEY not in known
    assert json.dumps(known, sort_keys=True) == json.dumps(before, sort_keys=True)
    assert known[FAILING_NEW_KEY] == [FRESH]


def test_a_baseline_that_does_not_know_its_repositories_calls_nothing_no_baseline(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    record = _classify(
        ledger, Baseline(failed=[OLD], source="junit"), _cases(OLD, FRESH, UNMEASURED)
    )
    assert NO_BASELINE_KEY not in record
    assert record[FAILING_NEW_KEY] == sorted([FRESH, UNMEASURED])


# --- the headline and the status page -------------------------------------------------------------


def _headline(tmp_path: Path, repositories: list[str] | None) -> tuple[str, list[str]]:
    ledger = _ledger(tmp_path)
    baseline = Baseline(failed=[OLD], source="junit", repositories=repositories)
    _classify(ledger, baseline, _cases(OLD, FRESH, UNMEASURED))
    data = {"build_ok": False, "compiled": True, "tests_passed": 10, "tests_failed": 3}
    assert failed_tests_cell(data, ledger) in build_headline(data, ledger)[1]
    _state, cells, notes = build_headline(data, ledger)
    return cells, notes


def test_the_headline_counts_the_three_classes(tmp_path: Path) -> None:
    cells, _notes = _headline(tmp_path, ["billing-service"])
    assert "**Tests failed:** 3 (1 at baseline, 1 new, 1 no baseline)" in cells
    # The harness reads the two counts back from the header.
    assert _TESTS_PASSED.search(cells)["n"] == "10"
    assert _TESTS_FAILED.search(cells)["n"] == "3"


def test_the_status_page_lists_the_repositories_without_a_baseline(tmp_path: Path) -> None:
    _cells, notes = _headline(tmp_path, ["billing-service"])
    note = next(n for n in notes if n.startswith("**No baseline:"))
    assert "`orders`" in note and "billing-service" not in note
    assert re.search(r"\b1 failing test\b", note)


def test_the_headline_of_a_measured_estate_reads_as_before(tmp_path: Path) -> None:
    cells, notes = _headline(tmp_path, None)
    assert "**Tests failed:** 3 (1 at baseline, 2 new)" in cells
    assert not any("No baseline" in n for n in notes)
    measured, notes = _headline(tmp_path / "second", ["billing-service", "orders"])
    assert measured == cells
    assert not any("No baseline" in n for n in notes)


def test_a_report_older_than_the_preflight_is_not_a_measurement(tmp_path: Path) -> None:
    old = _surefire(tmp_path, "orders", "pkg.BetaTest", fails=True)
    os.utime(old, (1_000.0, 1_000.0))
    _surefire(tmp_path, "billing-service", "pkg.AlphaTest", fails=False)
    cases = parse_surefire(tmp_path, newer_than=2_000.0)
    assert measured_repositories(tmp_path, cases, newer_than=2_000.0) == ["billing-service"]
