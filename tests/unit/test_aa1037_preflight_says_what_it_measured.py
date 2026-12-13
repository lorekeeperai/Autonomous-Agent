"""The preflight says what it measured.

The baseline records its repositories whatever its source, so a failing test of a repository
cloned after the preflight reads `no baseline`; the published recipe drops the properties the
gate sets itself and names them; a baseline whose repositories were already known is unchanged.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.harness import build_recipe as gate_recipe
from autonomous_agent.nodes import test_preflight
from autonomous_agent.nodes.test_preflight import (
    BASELINE_CASES_FILE,
    BASELINE_KEY,
    FAILING_NEW_KEY,
    NO_BASELINE_KEY,
    NO_BASELINE_REPOSITORIES_KEY,
    RESERVED_PROPERTIES,
    TEST_REPAIRS_KEY,
    Baseline,
    BuildRecipe,
    PreflightReport,
    SurefireCase,
    classify_after_build,
    recipe_block,
    recipe_document,
    recipe_page,
    without_baseline,
    write_cases,
)

START = "billing-service"
LATER = "orders"
OLD = "pkg.BillingTest#wasRedBefore"
FRESH = "pkg.BillingTest#brokeNow"
LATER_ONE = f"scratch/{LATER}: OrdersTest.addsMoney:144 expected:<1> but was:<2> — fails before too"
LATER_TWO = f"scratch/{LATER}: OrdersTest.initPayment:168 » NullPointer — fails before too"


def _members_root(tmp_path: Path) -> dict[str, Any]:
    """A run whose workspace holds the start repository beside `scratch/`."""
    run_dir = tmp_path / "runs" / "r1"
    workspace = run_dir / "workspace"
    (workspace / START / ".git").mkdir(parents=True)
    (workspace / START / "a.txt").write_text("a\n", encoding="utf-8")
    (run_dir / "shared").mkdir()
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "shared": str(run_dir / "shared"),
        "workspace": str(workspace),
        "implement_code": True,
    }


def _surefire(workspace: Path, relative: str, classname: str, *, fails: bool) -> None:
    path = workspace / relative / "target" / "surefire-reports" / f"TEST-{classname}.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = '<failure message="boom"/>' if fails else ""
    path.write_text(
        f'<testsuite><testcase classname="{classname}" name="one">{body}</testcase></testsuite>',
        encoding="utf-8",
    )


def _measure(ledger: dict[str, Any], agent: Any) -> Baseline | None:
    runner = test_preflight.TestPreflight(agent, ledger, workspace=Path(ledger["workspace"]))
    return asyncio.run(runner._measure())


def _agent(report: PreflightReport, **attributes: Any) -> Any:
    class Agent:
        async def invoke_async(self, *_a: Any, **_k: Any) -> Any:
            return SimpleNamespace(structured_output=report)

    agent = Agent()
    for name, value in attributes.items():
        setattr(agent, name, value)
    return agent


# --- (1) the baseline always records its repositories ---------------------------------------------


def test_a_baseline_from_the_report_alone_records_the_repositories_the_report_names(
    tmp_path: Path,
) -> None:
    ledger = _members_root(tmp_path)
    report = PreflightReport(
        command="build test",
        tests_passed=3,
        tests_failed=1,
        failures=[{"test": OLD, "error": "boom"}],
        modules_not_compiling=[f"scratch/{LATER}/core"],
        recipes=[BuildRecipe(repository=".", command="build test")],
    )
    baseline = _measure(ledger, _agent(report))
    assert baseline is not None and baseline.source == "report"
    assert baseline.repositories == [START, LATER]
    assert ledger[BASELINE_KEY]["repositories"] == [START, LATER]


def test_a_baseline_that_names_no_repository_records_the_start_repository(tmp_path: Path) -> None:
    ledger = _members_root(tmp_path)
    baseline = _measure(ledger, _agent(PreflightReport(command="build test", tests_passed=4)))
    assert baseline is not None and baseline.source == "report"
    assert baseline.repositories == [START]


def test_a_session_file_without_repositories_records_the_start_repository(tmp_path: Path) -> None:
    ledger = _members_root(tmp_path)
    agent_dir = tmp_path / "agent"
    write_cases(
        agent_dir / BASELINE_CASES_FILE,
        {OLD: SurefireCase(OLD, "fail", "boom"), "pkg.T#ok": SurefireCase("pkg.T#ok", "pass")},
    )
    agent = _agent(
        PreflightReport(command="build test", tests_passed=1, tests_failed=1),
        last_outcome=SimpleNamespace(agent_dir=agent_dir),
    )
    baseline = _measure(ledger, agent)
    assert baseline is not None and baseline.source == "surefire" and baseline.failed == [OLD]
    assert baseline.repositories == [START]


def test_failures_of_a_repository_cloned_after_the_preflight_read_no_baseline(
    tmp_path: Path,
) -> None:
    ledger = _members_root(tmp_path)
    workspace = Path(ledger["workspace"])
    (workspace / "scratch" / LATER).mkdir(parents=True)
    baseline = Baseline(failed=[OLD], source="surefire", tests_total=24, repositories=[START])
    report = IntegrationReport(
        build_ok=False,
        compiled=True,
        workspace_present=True,
        tests_passed=10,
        tests_failed=4,
        status_markdown="x",
        baseline_failing=[OLD],
        failures=[f"{OLD} - boom", f"{FRESH} - boom", LATER_ONE, LATER_TWO],
    )
    classify_after_build(
        ledger,
        baseline,
        SimpleNamespace(structured_output=report),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    record = ledger[TEST_REPAIRS_KEY]
    assert record["baseline_failing_now"] == [OLD]
    assert record[NO_BASELINE_KEY] == sorted([LATER_ONE, LATER_TWO])
    assert record[NO_BASELINE_REPOSITORIES_KEY] == [LATER]
    # The start repository's own failure stays new.
    assert f"{FRESH} - boom" in record[FAILING_NEW_KEY]
    assert f"{FRESH} - boom" not in record[NO_BASELINE_KEY]


def test_a_repository_lead_places_a_failure_line(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / START / ".git").mkdir(parents=True)
    (workspace / "scratch" / LATER).mkdir(parents=True)
    (workspace / "docs").mkdir()
    lines = [
        LATER_ONE,
        f"`{LATER}`: OrdersTest.other:3 boom",
        f"{START}: BillingTest.fresh:9 boom",
        f"scratch/{LATER} does not compile",
        "docs: a sentence about a directory that is no repository",
    ]
    entries, repositories = without_baseline(lines, [START], workspace)
    assert entries == sorted(lines[:2])
    assert repositories == [LATER]
    # Not known stays not known.
    assert without_baseline(lines, None, workspace) == ([], [])


# --- (2) the recipe drops what the gate sets itself -----------------------------------------------


def test_the_reserved_names_are_the_gates() -> None:
    assert RESERVED_PROPERTIES == gate_recipe.RESERVED


def test_the_published_recipe_drops_the_reserved_properties_and_names_them() -> None:
    recipe = BuildRecipe(
        repository=".",
        command=(
            "mvn -B -o -Dmaven.repo.local=/home/agent/.m2/session-7 -DskipTests "
            "-Dmaven.test.skip=false -Dstyle.skip=true test"
        ),
        properties={
            "maven.repo.local": "/home/agent/.m2/session-7",
            "skipTests": "false",
            "maven.test.skip": "false",
            "style.skip": "true",
        },
    )
    document, dropped = recipe_document([recipe])
    entry = document["repositories"]["."]
    assert entry["properties"] == {"style.skip": "true"}
    assert entry["command"] == "mvn -B -o -Dstyle.skip=true test"
    assert sorted(d["name"] for d in dropped) == sorted(RESERVED_PROPERTIES)
    assert all(d["repository"] == "." for d in dropped)
    page = recipe_page(document, dropped)
    block = recipe_block(document)
    assert block is not None
    for text in (page, block["text"]):
        assert "session-7" not in text
        assert "-DskipTests" not in text and "-Dmaven.test.skip" not in text
    for name in RESERVED_PROPERTIES:
        assert f"`{name}`" in page
    assert "the gate sets" in page


def test_a_recipe_without_reserved_names_is_published_as_it_was() -> None:
    recipe = BuildRecipe(
        repository="scratch/orders/",
        command="mvn -B -o test -Dstyle.skip=true",
        properties={"style.skip": "true", "bad name": "x"},
        observed="fails without it",
    )
    document, dropped = recipe_document([recipe])
    assert document == {
        "repositories": {
            "scratch/orders": {
                "command": "mvn -B -o test -Dstyle.skip=true",
                "properties": {"style.skip": "true"},
                "observed": "fails without it",
            }
        }
    }
    assert dropped == [{"repository": "scratch/orders", "name": "bad name"}]
    assert "the gate sets" not in recipe_page(document, dropped)


# --- (3) a baseline whose repositories were known is unchanged ------------------------------------


def test_repositories_known_from_the_report_files_are_recorded_as_before(tmp_path: Path) -> None:
    ledger = _members_root(tmp_path)
    workspace = Path(ledger["workspace"])

    class Agent:
        async def invoke_async(self, *_a: Any, **_k: Any) -> Any:
            _surefire(workspace, f"scratch/{LATER}", "pkg.AlphaTest", fails=True)
            return SimpleNamespace(
                structured_output=PreflightReport(
                    command="build test",
                    tests_failed=1,
                    recipes=[BuildRecipe(repository=".", command="build test")],
                )
            )

    baseline = _measure(ledger, Agent())
    assert baseline is not None and baseline.source == "surefire"
    # The files' word alone: the start repository wrote no report and is not added.
    assert baseline.repositories == [LATER]
    assert baseline.failed == ["pkg.AlphaTest#one"]
    assert baseline.note == ""


def test_a_workspace_that_is_one_repository_stays_not_known_without_report_files(
    tmp_path: Path,
) -> None:
    ledger = _members_root(tmp_path)
    workspace = Path(ledger["workspace"])
    (workspace / ".git").mkdir()
    report = PreflightReport(
        command="build test", tests_passed=3, modules_not_compiling=[f"{START}"]
    )
    baseline = _measure(ledger, _agent(report))
    assert baseline is not None and baseline.repositories is None
    assert "repositories" not in ledger[BASELINE_KEY]
