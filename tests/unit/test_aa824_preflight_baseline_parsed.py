"""The preflight baseline is parsed, not transcribed.

On a backend whose preflight session works on a tree it discards, the orchestrating side finds no
report file. Three parts:

1. the session parses its own report files with the product's parser and leaves the parsed cases in
   its agent directory (`baseline_cases.json`); the orchestrating side reads them when its own
   workspace holds no report;
2. the agent is told not to list failures when its run wrote report files;
3. ids the agent does report are validated, and a refused one is a finding on the trace.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.agent_main import run_agent
from autonomous_agent.agent_protocol import KIND_PREFLIGHT, AgentSpec
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.test_preflight import (
    BASELINE_CASES_FILE,
    NODE_TEST_PREFLIGHT_PROMPT,
    PHASE_CASES_PUBLISHED,
    PHASE_IDS_DROPPED,
    REPORT_FILES_RULE,
    TEST_PREFLIGHT_NODE,
    TEST_PREFLIGHT_PROMPT,
    FailingTest,
    PreflightReport,
    SurefireCase,
    TestPreflight,
    publish_cases,
    read_cases,
    validate_reported,
    write_cases,
)
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from autonomous_agent.toolchain import MAVEN, NODE
from tests.unit.test_agent_main import FakeAgent as MainFakeAgent
from tests.unit.test_agent_main import FakeClient, _launch
from tests.unit.test_agent_main import _settings as main_settings
from tests.unit.test_test_preflight_runner import FakeAgent, _events, _run, _write_report

CASES = {
    "com.x.FooTest#ok": SurefireCase("com.x.FooTest#ok", "pass"),
    "com.x.FooTest#fails": SurefireCase("com.x.FooTest#fails", "fail", "expected 1"),
    "com.y.BarTest#errs": SurefireCase("com.y.BarTest#errs", "fail", "NPE"),
}


# --- the cases file -------------------------------------------------------------------------------


def test_the_cases_file_round_trips_and_a_bad_one_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "agent" / BASELINE_CASES_FILE
    write_cases(path, CASES)
    assert read_cases(path) == CASES
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["total"] == 3 and document["failed_count"] == 2
    assert read_cases(tmp_path / "absent.json") == {}
    path.write_text("{not json", encoding="utf-8")
    assert read_cases(path) == {}
    path.write_text(json.dumps({"failed": "x", "passed": 3}), encoding="utf-8")
    assert read_cases(path) == {}


def test_publish_cases_parses_the_tree_and_writes_nothing_without_reports(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (tree / "mod-a").mkdir(parents=True)
    record = publish_cases(agent_dir, tree, MAVEN)
    assert record == {"total": 0, "failed": 0, "published": False}
    assert not (agent_dir / BASELINE_CASES_FILE).exists()
    _write_report(tree / "mod-a", "com.x.FooTest", {"ok": "", "fails": "expected 1"})
    record = publish_cases(agent_dir, tree, MAVEN)
    assert record == {"total": 2, "failed": 1, "published": True}
    assert sorted(read_cases(agent_dir / BASELINE_CASES_FILE)) == [
        "com.x.FooTest#fails",
        "com.x.FooTest#ok",
    ]
    # Never raises: a path that cannot be parsed or written is a record, not an exception.
    assert (
        publish_cases(tmp_path / "no-such-dir", tmp_path / "nowhere", MAVEN)["published"] is False
    )


# --- part 1, the session's half: `run_agent` publishes the parsed cases ---------------------------


class _BuildingAgent(MainFakeAgent):
    """The preflight agent of a session: its 'build' writes report files into the session's tree."""

    def __init__(self, tree: Path, **kwargs: Any) -> None:
        super().__init__(tool_names=sorted(SANDBOX_TOOLS), **kwargs)
        self.tree = tree

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        _write_report(self.tree / "mod-a", "com.x.FooTest", {"ok": "", "fails": "expected 1"})
        return await super().invoke_async(task, invocation_state)


def _session(tmp_path: Path, agent: Any, tree: Path) -> Path:
    settings = main_settings(tmp_path, AA_IMPLEMENT_CODE="true")
    spec = AgentSpec(kind=KIND_PREFLIGHT, role="developer", label="developer[test_preflight]")
    agent_dir = _launch(tmp_path, spec, settings)
    run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(test_preflight=SimpleNamespace(agent=agent)),
        client_factory=lambda s, env: FakeClient(),
        sandbox_factory=lambda s: object(),
        workspace=tree,
        container_workspace=tree,
    )
    return agent_dir


def test_the_session_publishes_its_parsed_cases_beside_its_output(tmp_path: Path) -> None:
    tree = tmp_path / "local-tree"
    (tree / "mod-a").mkdir(parents=True)
    (tree / "mod-a" / "pom.xml").write_text("<project/>", encoding="utf-8")
    agent = _BuildingAgent(tree, structured=PreflightReport(command="mvn test", tests_passed=1))
    agent_dir = _session(tmp_path / "s", agent, tree)
    cases = read_cases(agent_dir / BASELINE_CASES_FILE)
    assert {t: c.outcome for t, c in cases.items()} == {
        "com.x.FooTest#ok": "pass",
        "com.x.FooTest#fails": "fail",
    }
    events = [
        json.loads(line)
        for line in (agent_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    published = [e for e in events if e.get("phase") == PHASE_CASES_PUBLISHED]
    assert len(published) == 1 and published[0]["node"] == TEST_PREFLIGHT_NODE
    assert published[0]["total"] == 2 and published[0]["failed"] == 1
    assert published[0]["published"] is True


def test_the_session_publishes_even_when_its_agent_died_after_the_build(tmp_path: Path) -> None:
    tree = tmp_path / "local-tree"
    (tree / "mod-a").mkdir(parents=True)
    agent = _BuildingAgent(tree, raises=RuntimeError("the last turn was empty"))
    agent_dir = _session(tmp_path / "s", agent, tree)
    assert len(read_cases(agent_dir / BASELINE_CASES_FILE)) == 2


# --- part 1, the orchestrating half: parsed cases, not prose --------------------------------------


class _Contained(FakeAgent):
    """The dispatcher's stand-in: after a launch it carries `last_outcome.agent_dir`."""

    def __init__(self, agent_dir: Path, report: Any = None, **kwargs: Any) -> None:
        super().__init__(report, **kwargs)
        self.last_outcome = SimpleNamespace(agent_dir=agent_dir)


def test_exit_criteria_a_preflight_with_report_files_returns_parsed_cases(tmp_path: Path) -> None:
    """The session's tree is gone, its parsed cases are in its agent
    directory, the agent listed nothing - the baseline is the files', and the event says so."""
    ledger, _workspace = _run(tmp_path)
    agent_dir = tmp_path / "agents" / "developer-preflight"
    write_cases(agent_dir / BASELINE_CASES_FILE, CASES)
    report = PreflightReport(command="mvn -B -fae test", tests_passed=1, tests_failed=2)
    preflight = TestPreflight(_Contained(agent_dir, report), ledger)
    baseline = asyncio.run(preflight.result())
    assert baseline is not None
    assert baseline.source == "surefire", "parsed cases, not the agent's report"
    assert baseline.failed == ["com.x.FooTest#fails", "com.y.BarTest#errs"]
    assert baseline.errors["com.y.BarTest#errs"] == "NPE"
    assert baseline.tests_total == 3 and baseline.command == "mvn -B -fae test"
    done = _events(ledger)[-1]
    assert done["phase"] == "done" and done["source"] == "surefire"
    assert done["cases_from"] == "session"
    assert done["cases_total"] == 3 and done["cases_failed"] == 2
    assert done["reported_failures"] == 0 and done["reported_dropped"] == 0
    assert done["reported_passed"] == 1 and done["reported_failed"] == 2


def test_the_workspace_reports_stay_first_and_the_event_names_them(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    agent_dir = tmp_path / "agents" / "developer-preflight"
    write_cases(agent_dir / BASELINE_CASES_FILE, CASES)
    agent = _Contained(
        agent_dir,
        PreflightReport(command="mvn test", tests_passed=1, tests_failed=1),
        workspace=workspace,
        cases={"ok": "", "fails": "expected 1"},
    )
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.failed == ["com.x.FooTest#fails"]
    done = _events(ledger)[-1]
    assert done["cases_from"] == "workspace" and done["cases_total"] == 2


def test_the_published_cases_survive_a_failed_agent(tmp_path: Path) -> None:
    ledger, _workspace = _run(tmp_path)
    agent_dir = tmp_path / "agents" / "developer-preflight"
    write_cases(agent_dir / BASELINE_CASES_FILE, CASES)
    agent = _Contained(agent_dir, raises=RuntimeError("ContainerFailed"))
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.source == "surefire" and len(baseline.failed) == 2
    assert _events(ledger)[-1]["agent_failure"].startswith("RuntimeError")


# --- part 2: the agent is not asked to list what the files say ------------------------------------


def test_the_prompts_do_not_ask_for_the_failures_the_files_hold() -> None:
    for prompt in (TEST_PREFLIGHT_PROMPT, NODE_TEST_PREFLIGHT_PROMPT):
        assert "every failing test" not in prompt
        assert prompt.count(REPORT_FILES_RULE) == 1
    assert "leave `failures` empty" in REPORT_FILES_RULE
    assert "did not compile" in REPORT_FILES_RULE
    # The id shape is named for the run that wrote no report file.
    assert "`package.Class#method`" in TEST_PREFLIGHT_PROMPT
    assert "<repo>::<suite>::<test name>" in NODE_TEST_PREFLIGHT_PROMPT
    described = PreflightReport.model_json_schema()["properties"]["failures"]["description"]
    assert "empty" in described and "report file" in described


# --- part 3: reported ids are validated -----------------------------------------------------------


def _failing(*ids: str) -> list[FailingTest]:
    return [FailingTest(test=t, error="boom") for t in ids]


def test_validate_reported_without_report_files_checks_the_id_shape() -> None:
    accepted, dropped = validate_reported(
        _failing(
            "com.x.FooTest#fails",
            "FooTest#noPackage",
            "mod-b (module did not compile; tests not run)",
            "",
        ),
        {},
        MAVEN,
    )
    assert [f.test for f in accepted] == ["com.x.FooTest#fails"]
    assert [(d["test"], d["why"]) for d in dropped] == [
        ("FooTest#noPackage", "no package"),
        ("mod-b (module did not compile; tests not run)", "not a test id"),
    ]
    accepted, dropped = validate_reported(
        _failing("svc-a::suite one::does it", "suite one::does it", "does it"), {}, NODE
    )
    assert [f.test for f in accepted] == ["svc-a::suite one::does it"]
    assert [d["why"] for d in dropped] == ["no repository or suite", "no repository or suite"]


def test_validate_reported_against_report_files() -> None:
    # Maven: the files are the authority - nothing reported is added; what they do not hold as a
    # failure is a finding, what they hold is neither added nor a finding.
    accepted, dropped = validate_reported(
        _failing("com.x.FooTest#fails", "com.x.FooTest#ok", "com.z.GhostTest#invented"),
        CASES,
        MAVEN,
    )
    assert accepted == []
    assert [(d["test"], d["why"]) for d in dropped] == [
        ("com.x.FooTest#ok", "the report files say it passed"),
        ("com.z.GhostTest#invented", "in no report file"),
    ]
    # Node: a repository that wrote no report file is something the files cannot say.
    node_cases = {
        "svc-a::suite::passes": SurefireCase("svc-a::suite::passes", "pass"),
        "svc-a::suite::fails": SurefireCase("svc-a::suite::fails", "fail", "x"),
    }
    accepted, dropped = validate_reported(
        _failing("svc-a::suite::fails", "svc-a::suite::ghost", "svc-b::suite::fails"),
        node_cases,
        NODE,
    )
    assert [f.test for f in accepted] == ["svc-b::suite::fails"]
    assert [(d["test"], d["why"]) for d in dropped] == [
        ("svc-a::suite::ghost", "in no report file")
    ]


def test_a_report_only_baseline_drops_bad_ids_with_a_finding(tmp_path: Path) -> None:
    ledger, _workspace = _run(tmp_path)
    report = PreflightReport(
        command="make test",
        tests_passed=5,
        tests_failed=3,
        failures=_failing(
            "com.x.FooTest#fails", "FooTest#noPackage", "mod-b (module did not compile)"
        ),
    )
    baseline = asyncio.run(TestPreflight(FakeAgent(report), ledger).result())
    assert baseline is not None and baseline.source == "report"
    assert baseline.failed == ["com.x.FooTest#fails"], "never entered silently"
    assert "2 reported ids dropped" in baseline.note
    events = _events(ledger)
    dropped = [e for e in events if e["phase"] == PHASE_IDS_DROPPED]
    assert len(dropped) == 1 and dropped[0]["count"] == 2
    assert {d["why"] for d in dropped[0]["dropped"]} == {"no package", "not a test id"}
    done = events[-1]
    assert done["phase"] == "done" and done["cases_from"] == "none"
    assert done["reported_failures"] == 3 and done["reported_dropped"] == 2
    assert done["failed"] == 1


def test_a_node_repository_without_report_files_keeps_its_reported_failures(
    tmp_path: Path,
) -> None:
    ledger, _workspace = _run(tmp_path)
    agent_dir = tmp_path / "agents" / "developer-preflight"
    write_cases(
        agent_dir / BASELINE_CASES_FILE,
        {
            "svc-a::suite::passes": SurefireCase("svc-a::suite::passes", "pass"),
            "svc-a::suite::fails": SurefireCase("svc-a::suite::fails", "fail", "x"),
        },
    )
    report = PreflightReport(
        command="npm test",
        tests_passed=1,
        tests_failed=3,
        failures=_failing("svc-b::suite::fails", "svc-a::suite::ghost"),
    )
    preflight = TestPreflight(_Contained(agent_dir, report), ledger, toolchain=NODE)
    baseline = asyncio.run(preflight.result())
    assert baseline is not None and baseline.source == "junit"
    assert baseline.failed == ["svc-a::suite::fails", "svc-b::suite::fails"]
    assert baseline.tests_total == 3
    done = _events(ledger)[-1]
    assert done["reported_accepted"] == 1 and done["reported_dropped"] == 1
    trace = [e for e in read_trace(ledger) if e.get("phase") == PHASE_IDS_DROPPED]
    assert trace[0]["dropped"] == [{"test": "svc-a::suite::ghost", "why": "in no report file"}]


def test_failures_counted_and_not_listed_are_said(tmp_path: Path) -> None:
    """The agent left `failures` empty and no file was read - the baseline
    says the count it could not name instead of reading as green."""
    ledger, _workspace = _run(tmp_path)
    report = PreflightReport(command="mvn test", tests_passed=4, tests_failed=2)
    baseline = asyncio.run(TestPreflight(FakeAgent(report), ledger).result())
    assert baseline is not None and baseline.source == "report" and baseline.failed == []
    assert "2 failed tests" in baseline.note and "no report file" in baseline.note
    assert _events(ledger)[-1]["unlisted_failures"] == 2
