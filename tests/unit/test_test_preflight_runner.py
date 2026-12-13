"""The preflight agent and its launch.

`TestPreflight` runs one Executer-instance agent once, beside the authoring roles, and turns what it
finds into the baseline every later reader uses: the surefire reports first, the agent's own report
second; a page under `shared/`, a ledger key, one `test_preflight` event. It never raises - a preflight
that fails, times out or has nothing to measure is recorded and the run goes on without a baseline.
No Bedrock, no docker: a fake agent that writes surefire XML into the workspace.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    BASELINE_PAGE,
    PHASE_DONE,
    PHASE_FAILED,
    PHASE_SKIPPED,
    PHASE_STARTED,
    PREFLIGHT_TASK,
    TEST_PREFLIGHT_LABEL,
    TEST_PREFLIGHT_NODE,
    TEST_PREFLIGHT_TIMEOUT_S,
    Baseline,
    FailingTest,
    PreflightReport,
    TestPreflight,
    start_test_preflight,
)
from autonomous_agent.roles.factory import SANDBOX_TOOLS

_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="{cls}" tests="{n}">
{cases}
</testsuite>
"""


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "true",
        }
    )


def _write_report(module: Path, cls: str, cases: dict[str, str]) -> None:
    out = module / "target" / "surefire-reports"
    out.mkdir(parents=True, exist_ok=True)
    body = []
    for name, message in cases.items():
        if message:
            body.append(
                f'  <testcase classname="{cls}" name="{name}"><failure message="{message}">'
                f"{message}</failure></testcase>"
            )
        else:
            body.append(f'  <testcase classname="{cls}" name="{name}"/>')
    (out / f"TEST-{cls}.xml").write_text(
        _REPORT.format(cls=cls, n=len(cases), cases="\n".join(body))
    )


class FakeAgent:
    """The preflight agent: answers `report`, optionally writing surefire XML into `workspace` first."""

    def __init__(
        self,
        report: Any = None,
        *,
        workspace: Path | None = None,
        cases: dict[str, str] | None = None,
        raises: Exception | None = None,
        hang: bool = False,
        text: str = "",
        raise_after_writing: bool = False,
    ) -> None:
        self.report = report
        self.workspace = workspace
        self.cases = cases
        self.raises = raises
        self.hang = hang
        self.text = text
        #: The build ran and wrote its XML, then the agent died (`ContainerFailed`).
        self.raise_after_writing = raise_after_writing
        self.calls: list[Any] = []
        self.name = TEST_PREFLIGHT_LABEL
        self.tool_names = sorted(SANDBOX_TOOLS)

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        self.calls.append(task)
        if self.hang:
            await asyncio.sleep(3600)
        if self.raises is not None and not self.raise_after_writing:
            raise self.raises
        if self.workspace is not None and self.cases is not None:
            _write_report(self.workspace / "ts-a", "com.x.FooTest", self.cases)
        if self.raises is not None:
            raise self.raises
        return SimpleNamespace(
            structured_output=self.report,
            message={"role": "assistant", "content": [{"text": self.text}]},
        )


def _run(tmp_path: Path, *, populate: bool = True) -> tuple[dict[str, Any], Path]:
    ledger = new_run(_settings(tmp_path), "r1")
    workspace = Path(ledger["workspace"])
    if populate:
        (workspace / "ts-a").mkdir(parents=True)
        (workspace / "ts-a" / "pom.xml").write_text("<project/>")
    return ledger, workspace


def _events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("node") == TEST_PREFLIGHT_NODE]


def test_surefire_wins_over_the_report_and_the_page_is_written(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    report = PreflightReport(
        command="mvn -B -fae test",
        tests_passed=1,
        tests_failed=1,
        failures=[FailingTest(test="com.x.FooTest#wrong", error="the agent's reading")],
    )
    agent = FakeAgent(
        report, workspace=workspace, cases={"ok": "", "fails": "expected 1", "errs": "NPE"}
    )
    preflight = TestPreflight(agent, ledger)

    async def go() -> tuple[Baseline | None, Baseline | None]:
        assert preflight.start() is True
        assert preflight.start() is False, "started once"
        first = await preflight.result()
        second = await preflight.result()
        return first, second

    first, second = asyncio.run(go())
    assert first is not None and first is second, "one launch, one baseline"
    assert agent.calls == [PREFLIGHT_TASK]
    assert first.failed == ["com.x.FooTest#errs", "com.x.FooTest#fails"], "surefire, not the report"
    assert first.errors == {"com.x.FooTest#errs": "NPE", "com.x.FooTest#fails": "expected 1"}
    assert first.tests_total == 3 and first.source == "surefire"
    assert first.command == "mvn -B -fae test", "the command is the agent's"
    assert first.elapsed_s is not None and first.elapsed_s >= 0
    assert preflight.baseline is first and preflight.finished_at is not None
    # The page, the ledger key and the events.
    page = Path(ledger["shared"]) / BASELINE_PAGE
    assert page.exists() and first.preflight_line() in page.read_text()
    assert Baseline.from_dict(ledger[BASELINE_KEY]) == first
    phases = [e["phase"] for e in _events(ledger)]
    # The id the agent reported and no report file holds is a finding.
    assert phases == [PHASE_STARTED, "ids_dropped", PHASE_DONE]
    done = _events(ledger)[-1]
    assert done["failed"] == 2 and done["tests"] == first.failed
    assert done["tests_total"] == 3 and done["source"] == "surefire"
    assert done["role"] == TEST_PREFLIGHT_LABEL and done["command"] == "mvn -B -fae test"
    assert isinstance(done["elapsed_s"], float)
    started = _events(ledger)[0]
    assert (
        started["timeout_s"] == TEST_PREFLIGHT_TIMEOUT_S and started["role"] == TEST_PREFLIGHT_LABEL
    )


def test_the_report_is_the_fallback_when_no_surefire_report_exists(tmp_path: Path) -> None:
    ledger, _workspace = _run(tmp_path)
    report = PreflightReport(
        command="npm test",
        tests_passed=4,
        tests_failed=1,
        failures=[FailingTest(test="cart.spec#adds", error="expected 2")],
    )
    baseline = asyncio.run(TestPreflight(FakeAgent(report), ledger).result())
    assert baseline is not None
    assert baseline.failed == ["cart.spec#adds"] and baseline.errors == {
        "cart.spec#adds": "expected 2"
    }
    assert baseline.tests_total == 5 and baseline.source == "report"
    # Stale surefire output from before the preflight is not read as its result.
    ledger, workspace = _run(tmp_path / "stale")
    _write_report(workspace / "old", "com.x.OldTest", {"broken": "stale"})
    import os
    import time

    then = time.time() - 3600
    for path in (workspace / "old").rglob("*.xml"):
        os.utime(path, (then, then))
    baseline = asyncio.run(TestPreflight(FakeAgent(report), ledger).result())
    assert baseline is not None and baseline.failed == [
        "cart.spec#adds"
    ], "the stale report is ignored"


def test_a_green_suite_is_a_baseline_of_zero(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    agent = FakeAgent(
        PreflightReport(command="mvn test", tests_passed=2),
        workspace=workspace,
        cases={"a": "", "b": ""},
    )
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.failed == [] and baseline.tests_total == 2
    assert baseline.preflight_line() == "PREFLIGHT_FAILED_TESTS: 0 — none"
    assert _events(ledger)[-1]["failed"] == 0


def test_skips_an_empty_workspace_without_a_call(tmp_path: Path) -> None:
    ledger, _workspace = _run(tmp_path, populate=False)
    agent = FakeAgent(PreflightReport())
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is None and agent.calls == []
    events = _events(ledger)
    assert [e["phase"] for e in events] == [PHASE_SKIPPED]
    assert "empty" in events[0]["why"]
    assert BASELINE_KEY not in ledger and not (Path(ledger["shared"]) / BASELINE_PAGE).exists()
    # An in-process agent without a shell cannot run a test: skipped, named, no call.
    ledger, _workspace = _run(tmp_path / "noshell")
    shell_less = FakeAgent(PreflightReport())
    shell_less.tool_names = []
    assert asyncio.run(TestPreflight(shell_less, ledger).result()) is None
    assert shell_less.calls == [] and "shell" in _events(ledger)[0]["why"]
    # A contained stand-in carries no `tool_names`; it is launched.
    ledger, _workspace = _run(tmp_path / "contained")
    stand_in = FakeAgent(PreflightReport(command="c", tests_passed=1))
    del stand_in.tool_names
    assert asyncio.run(TestPreflight(stand_in, ledger).result()) is not None


def test_a_failing_agent_records_failed_and_never_raises(tmp_path: Path) -> None:
    ledger, _workspace = _run(tmp_path)
    agent = FakeAgent(raises=RuntimeError("container died"))
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is None
    events = _events(ledger)
    assert [e["phase"] for e in events] == [PHASE_STARTED, PHASE_FAILED]
    assert "RuntimeError: container died" in events[-1]["error"]
    assert BASELINE_KEY not in ledger
    # An agent that answers with no report and no surefire output did not measure anything.
    ledger, _workspace = _run(tmp_path / "noreport")
    assert asyncio.run(TestPreflight(FakeAgent(None), ledger).result()) is None
    assert "no PreflightReport" in _events(ledger)[-1]["error"]
    # `did_not_finish` is the agent saying it could not run the tests: failed, with its reason.
    ledger, _workspace = _run(tmp_path / "dnf")
    dnf = PreflightReport(did_not_finish="no build tool found")
    assert asyncio.run(TestPreflight(FakeAgent(dnf), ledger).result()) is None
    assert "no build tool found" in _events(ledger)[-1]["error"]


def test_a_timeout_is_recorded(tmp_path: Path) -> None:
    ledger, _workspace = _run(tmp_path)
    agent = FakeAgent(PreflightReport(), hang=True)
    baseline = asyncio.run(TestPreflight(agent, ledger, timeout_s=0.05).result())
    assert baseline is None
    events = _events(ledger)
    assert events[-1]["phase"] == PHASE_FAILED and "timed out" in events[-1]["error"]
    assert events[0]["timeout_s"] == 0.05


def test_start_test_preflight_starts_the_roles_runner_or_no_ops() -> None:
    assert start_test_preflight("roles") is False, "a stub without a runner is a no-op"
    assert start_test_preflight(SimpleNamespace(test_preflight=None)) is False

    class Runner:
        def __init__(self) -> None:
            self.started = 0

        def start(self) -> bool:
            self.started += 1
            return self.started == 1

    runner = Runner()
    roles = SimpleNamespace(test_preflight=runner)

    async def go() -> tuple[bool, bool]:
        return start_test_preflight(roles), start_test_preflight(roles)

    assert asyncio.run(go()) == (True, False)


def test_the_baseline_survives_the_ledger_document(tmp_path: Path) -> None:
    """`ledger[BASELINE_KEY]` is plain JSON: what `ledger.json` and the container stash carry."""
    ledger, workspace = _run(tmp_path)
    agent = FakeAgent(PreflightReport(command="mvn test"), workspace=workspace, cases={"x": "boom"})
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None
    assert json.loads(json.dumps(ledger[BASELINE_KEY]))["failed"] == ["com.x.FooTest#x"]


def test_contain_substitutes_the_dispatchers_stand_in_until_started(tmp_path: Path) -> None:
    """`graph.build_graph` calls `contain(dispatcher)` on a contained run: the built Agent is kept as
    `built`, the stand-in runs; a runner already started is left as it is."""
    ledger, _workspace = _run(tmp_path)
    built = FakeAgent(PreflightReport(command="c", tests_passed=1))
    stand_in = FakeAgent(PreflightReport(command="contained", tests_passed=2))
    dispatcher = SimpleNamespace(preflight_agent=lambda: stand_in)
    preflight = TestPreflight(built, ledger)
    preflight.contain(dispatcher)
    assert preflight.agent is stand_in and preflight.built is built
    assert preflight.label == TEST_PREFLIGHT_LABEL
    baseline = asyncio.run(preflight.result())
    assert baseline is not None and baseline.command == "contained" and built.calls == []

    async def started_first() -> None:
        late = TestPreflight(built, ledger)
        late.start()
        late.contain(dispatcher)
        assert late.agent is built, "a started runner keeps its agent"
        await late.result()

    asyncio.run(started_first())


# --- the disk is the authority even when the agent is not --------------------------------------------


_CONTAINER_FAILED = RuntimeError(
    "ContainerFailed: executer[test_preflight] (aa-x-preflight-executer-preflight-1): "
    "the agent returned no PreflightReport"
)


def test_a_failing_agent_that_wrote_surefire_reports_yields_the_surefire_baseline(
    tmp_path: Path,
) -> None:
    """The preflight's Maven run wrote its surefire reports, then the agent's last turn was
    empty and the container exited 1. The measurement is on disk; it is the baseline."""
    ledger, workspace = _run(tmp_path)
    agent = FakeAgent(
        None,
        workspace=workspace,
        cases={"a": "boom", "b": ""},
        raises=_CONTAINER_FAILED,
        raise_after_writing=True,
    )
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.source == "surefire"
    assert baseline.failed == ["com.x.FooTest#a"] and baseline.tests_total == 2
    assert baseline.note == f"RuntimeError: {_CONTAINER_FAILED}"
    page = (Path(ledger["shared"]) / BASELINE_PAGE).read_text()
    assert (
        "PREFLIGHT_FAILED_TESTS: 1" in page and f"Note: RuntimeError: {_CONTAINER_FAILED}" in page
    )
    assert ledger[BASELINE_KEY] == baseline.as_dict()
    events = _events(ledger)
    assert [e["phase"] for e in events] == [PHASE_STARTED, PHASE_DONE]
    assert events[-1]["failed"] == 1 and events[-1]["source"] == "surefire"
    assert events[-1]["agent_failure"] == f"RuntimeError: {_CONTAINER_FAILED}"
    # A successful agent's `done` event carries no such field.
    ledger2, workspace2 = _run(tmp_path / "ok")
    ok = FakeAgent(PreflightReport(), workspace=workspace2, cases={"a": "boom"})
    assert asyncio.run(TestPreflight(ok, ledger2).result()) is not None
    assert "agent_failure" not in _events(ledger2)[-1]


def test_exit_criteria_preflight_surefire_fallback(tmp_path: Path) -> None:
    """The surefire fallback: reports on disk are the baseline when the agent fails; none on disk is `failed`."""
    failure = f"RuntimeError: {_CONTAINER_FAILED}"
    ledger, workspace = _run(tmp_path / "with")
    agent = FakeAgent(
        None,
        workspace=workspace,
        cases={"a": "boom", "b": "", "c": "bang"},
        raises=_CONTAINER_FAILED,
        raise_after_writing=True,
    )
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.source == "surefire"
    assert baseline.failed == ["com.x.FooTest#a", "com.x.FooTest#c"]
    assert baseline.errors == {"com.x.FooTest#a": "boom", "com.x.FooTest#c": "bang"}
    assert baseline.note == failure
    page = (Path(ledger["shared"]) / BASELINE_PAGE).read_text()
    assert page.count("PREFLIGHT_FAILED_TESTS: 2") == 1 and f"Note: {failure}" in page
    assert ledger[BASELINE_KEY] == baseline.as_dict()
    events = _events(ledger)
    assert [e["phase"] for e in events] == [PHASE_STARTED, PHASE_DONE]
    assert events[-1]["agent_failure"] == failure
    # the same agent without reports on disk: `failed`
    ledger2, _workspace2 = _run(tmp_path / "without")
    assert (
        asyncio.run(TestPreflight(FakeAgent(None, raises=_CONTAINER_FAILED), ledger2).result())
        is None
    )
    events2 = _events(ledger2)
    assert [e["phase"] for e in events2] == [PHASE_STARTED, PHASE_FAILED]
    assert events2[-1]["error"] == failure
    assert BASELINE_KEY not in ledger2
