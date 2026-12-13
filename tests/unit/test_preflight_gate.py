"""Graph and Executer carry the baseline.

`PreflightGate` sits in front of the `developer` node - whatever shape it has - awaits the baseline and
appends one block to the task; `IntegrationNode` does the same for the Executer and, after the build,
classifies every repaired pre-existing test with the one pure function. No Bedrock, no docker.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.agent.agent_result import AgentResult
from strands.multiagent.base import MultiAgentBase, MultiAgentResult, Status
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.content import ContentBlock, Message

from autonomous_agent.config import Settings
from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.ledger import append_trace, new_run, read_trace
from autonomous_agent.nodes.base import node_result, payload_of
from autonomous_agent.nodes.integration import IntegrationNode, build_integration
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    TEST_REPAIRS_KEY,
    TEST_REPAIRS_NODE,
    Baseline,
    PreflightGate,
    TestPreflight,
    baseline_block,
    declared_repairs,
    with_block,
)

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


class _Done:
    """A finished preflight: `result()` answers the baseline at once and counts the calls."""

    def __init__(self, baseline: Baseline | None) -> None:
        self._baseline = baseline
        self.calls = 0
        self.started = 0
        self.finished_at = 100.0

    def start(self) -> bool:
        self.started += 1
        return self.started == 1

    async def result(self) -> Baseline | None:
        self.calls += 1
        return self._baseline


class _Inner(MultiAgentBase):
    """A developer-node stand-in of the `MultiAgentBase` shape (DevPool, SegmentedAuthor, ContainedRole)."""

    def __init__(self) -> None:
        super().__init__()
        self.name = "developer"
        self.seen: list[Any] = []

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        self.seen.append((task, invocation_state))
        return node_result("developer", {"tasks": []})


class _BareAgent:
    """A developer-node stand-in of the bare `Agent` shape: answers an `AgentResult`."""

    def __init__(self) -> None:
        self.seen: list[Any] = []

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> AgentResult:
        self.seen.append(task)
        return AgentResult(
            stop_reason="end_turn",
            message=Message(role="assistant", content=[ContentBlock(text='{"tasks": []}')]),
            metrics=EventLoopMetrics(),
            state={},
        )


def _baseline() -> Baseline:
    return Baseline(
        failed=["com.x.FooTest#a", "com.x.BarTest#b", "com.x.BazTest#c"],
        errors={"com.x.FooTest#a": "boom"},
        tests_total=10,
        command="mvn test",
        source="surefire",
    )


def test_with_block_appends_to_every_task_shape() -> None:
    block = {"text": "## block"}
    assert with_block("prompt", block) == [{"text": "prompt"}, block]
    assert with_block([{"text": "a"}, {"text": "b"}], block) == [
        {"text": "a"},
        {"text": "b"},
        block,
    ]
    assert with_block(None, block) == [{"text": "None"}, block]
    original = [{"text": "a"}]
    with_block(original, block)
    assert original == [{"text": "a"}], "never mutated: the blocks are shared with every reader"


def test_the_gate_appends_the_block_once_and_delegates_to_every_shape(tmp_path: Path) -> None:
    baseline = _baseline()
    preflight = _Done(baseline)
    inner = _Inner()
    gate = PreflightGate(inner, preflight, "developer")
    assert gate.name == "developer"
    task = [{"text": "Original Task: do it"}, {"text": "From design_gate: {...}"}]
    result = asyncio.run(gate.invoke_async(task, invocation_state={"k": "v"}))
    assert isinstance(result, MultiAgentResult) and set(result.results) == {"developer"}
    ((seen_task, state),) = inner.seen
    assert state == {"k": "v"}
    assert seen_task[:2] == task and len(seen_task) == 3, "one block appended, the rest untouched"
    assert seen_task[2] == baseline_block(baseline)
    assert "PREFLIGHT_FAILED_TESTS: 3 —" in seen_task[2]["text"]
    assert preflight.calls == 1
    # A bare Agent's `AgentResult` is wrapped under the node's id, as the Executer frame wraps its own.
    bare = _BareAgent()
    result = asyncio.run(PreflightGate(bare, _Done(baseline), "developer").invoke_async("prompt"))
    assert isinstance(result, MultiAgentResult) and result.status is Status.COMPLETED
    assert payload_of(result.results["developer"]) == '{"tasks": []}'
    assert bare.seen == [[{"text": "prompt"}, baseline_block(baseline)]]
    # No baseline (the preflight failed or was skipped): the task passes through unchanged.
    inner = _Inner()
    asyncio.run(PreflightGate(inner, _Done(None), "developer").invoke_async(task))
    assert inner.seen[0][0] == task


def test_the_gate_starts_a_runner_nobody_started(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    workspace = Path(ledger["workspace"])
    (workspace / "pom.xml").write_text("<project/>")
    calls: list[Any] = []

    class Agent:
        name = "developer[test_preflight]"

        def __init__(self) -> None:
            self.tool_names = ["sandbox_shell", "sandbox_file_editor"]

        async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
            calls.append(task)
            _write_report(workspace / "m", "com.x.T", {"a": "fails", "b": ""})
            return SimpleNamespace(structured_output=None)

    preflight = TestPreflight(Agent(), ledger)
    inner = _Inner()
    result = asyncio.run(PreflightGate(inner, preflight, "developer").invoke_async("go"))
    assert isinstance(result, MultiAgentResult)
    assert calls == [calls[0]] and len(calls) == 1, "started lazily, once"
    assert ledger[BASELINE_KEY]["failed"] == ["com.x.T#a"]
    assert "com.x.T#a" in inner.seen[0][0][-1]["text"]


class _Role:
    """The Executer stand-in: answers `report` and, when given, writes one surefire report per class
    (`cases`: class -> {method: failure message or ""}) into the workspace first - the build's output.
    """

    def __init__(
        self,
        report: IntegrationReport,
        *,
        workspace: Path | None = None,
        cases: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.report = report
        self.workspace = workspace
        self.cases = cases
        self.seen: list[Any] = []

    async def invoke_async(self, task: Any, invocation_state: Any = None, **kwargs: Any) -> Any:
        self.seen.append(task)
        if self.workspace is not None and self.cases is not None:
            for cls, methods in self.cases.items():
                _write_report(self.workspace / "svc", cls, methods)
        return AgentResult(
            stop_reason="end_turn",
            message=Message(
                role="assistant", content=[ContentBlock(text=self.report.model_dump_json())]
            ),
            metrics=EventLoopMetrics(),
            state={},
            structured_output=self.report,
        )


def _record_plan(ledger: dict[str, Any], declared: list[dict[str, str]]) -> None:
    """What `task_gate` leaves behind on accept: its `exit` event carrying the merged `Implementation`."""
    append_trace(
        ledger,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [{"id": "T1", "done": True}],
            "implemented": True,
            "implementation": {
                "requirement_ids": ["R1"],
                "files_added": [],
                "files_modified": ["svc/src/main/java/com/x/Foo.java"],
                "tests_added": ["svc/src/test/java/com/x/FooTest.java"],
                "test_command": "mvn test",
                "repaired_tests": declared,
            },
        },
    )


TASK = [
    {"text": "Original Task: do it"},
    {"text": 'From task_gate:\n{"tasks": ["T1"], "implemented": true}'},
]


def test_declared_repairs_are_read_from_the_task_gates_record(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    assert declared_repairs(ledger) == [], "no gate yet"
    declared = [
        {
            "test": "com.x.BarTest#b",
            "related_file": "svc/src/main/java/com/x/Foo.java",
            "reason": "r",
        }
    ]
    _record_plan(ledger, declared)
    assert declared_repairs(ledger) == declared
    append_trace(ledger, {"node": "task_gate", "phase": "exit", "implementation": None})
    assert declared_repairs(ledger) == [], "the last exit event is the one that counts"
    assert declared_repairs({"run_dir": str(tmp_path / "absent")}) == []


def test_the_executer_frame_classifies_after_the_build(tmp_path: Path) -> None:
    """Baseline: Foo#a, Bar#b, Baz#c fail. After the build Foo#a and Bar#b pass (surefire), the plan
    declares Bar#b against Foo.java (in the change) - so Foo#a is related by its class under test,
    Bar#b by the declaration; Baz#c still fails and is reported as `baseline_failing_now`."""
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    workspace = Path(ledger["workspace"])
    (workspace / "svc" / "src" / "main" / "java" / "com" / "x").mkdir(parents=True)
    (workspace / "svc" / "src" / "main" / "java" / "com" / "x" / "Foo.java").write_text(
        "class Foo {}"
    )
    (workspace / "svc" / "src" / "test" / "java" / "com" / "x").mkdir(parents=True)
    (workspace / "svc" / "src" / "test" / "java" / "com" / "x" / "BazTest.java").write_text(
        "edited"
    )
    baseline = _baseline()
    ledger[BASELINE_KEY] = baseline.as_dict()
    preflight = _Done(baseline)
    report = IntegrationReport(
        build_ok=False,
        compiled=True,
        workspace_present=True,
        tests_passed=9,
        tests_failed=1,
        status_markdown="one pre-existing failure left",
        baseline_failing=["com.x.BazTest#c"],
        repaired_tests=["com.x.FooTest#a"],
    )
    role = _Role(
        report, workspace=workspace, cases={"com.x.FooTest": {"a": ""}, "com.x.BarTest": {"b": ""}}
    )
    node = build_integration(role, ledger, preflight=preflight)
    assert isinstance(node, IntegrationNode) and node.preflight is preflight
    declared = [
        {
            "test": "com.x.BarTest#b",
            "related_file": "svc/src/main/java/com/x/Foo.java",
            "reason": "new limit",
        }
    ]
    _record_plan(ledger, declared)
    result = asyncio.run(node.invoke_async(TASK, invocation_state={}))
    assert isinstance(result, MultiAgentResult)
    # The integration pass's task carried the block for its audience: a related pre-existing
    # failure may be repaired, an unrelated one never.
    sent = role.seen[0]
    assert sent[-1] == baseline_block(baseline, audience="integration")
    assert "never repair, delete, disable or skip an unrelated one" in sent[-1]["text"]
    # The classification, in the ledger and the trace.
    repairs = ledger[TEST_REPAIRS_KEY]
    assert repairs["related"] == ["com.x.BarTest#b", "com.x.FooTest#a"]
    assert repairs["unrelated"] == [] and repairs["incidental"] == []
    assert repairs["baseline_failing_now"] == ["com.x.BazTest#c"]
    assert repairs["declared"] == declared and repairs["source"] == "surefire"
    assert repairs["build_files"] == []
    events = [e for e in read_trace(ledger) if e.get("node") == TEST_REPAIRS_NODE]
    assert len(events) == 1 and events[0]["related"] == repairs["related"]
    assert events[0]["baseline_failed"] == 3 and events[0]["repaired"] == 2
    # The stale surefire report the *preflight* wrote is not the build's: only newer files count. And an
    # unrelated repair - the test's own file edited, nothing relating it - is named.
    ledger2 = new_run(settings, "r2")
    ws2 = Path(ledger2["workspace"])
    (ws2 / "svc" / "src" / "test" / "java" / "com" / "x").mkdir(parents=True)
    (ws2 / "svc" / "src" / "test" / "java" / "com" / "x" / "BazTest.java").write_text("edited")
    role2 = _Role(
        IntegrationReport(build_ok=True, tests_passed=3, tests_failed=0, status_markdown="green"),
        workspace=ws2,
        cases={"com.x.FooTest": {"c": ""}},
    )
    preflight2 = _Done(Baseline(failed=["com.x.FooTest#c"], source="surefire"))
    asyncio.run(build_integration(role2, ledger2, preflight=preflight2).invoke_async(TASK))
    repairs2 = ledger2[TEST_REPAIRS_KEY]
    assert repairs2["unrelated"] == [] and repairs2["incidental"] == [
        "com.x.FooTest#c"
    ], "FooTest's own file is not in the change (BazTest.java is): incidental, not a violation"
    ledger3 = new_run(settings, "r3")
    ws3 = Path(ledger3["workspace"])
    (ws3 / "svc" / "src" / "test" / "java" / "com" / "x").mkdir(parents=True)
    (ws3 / "svc" / "src" / "test" / "java" / "com" / "x" / "FooTest.java").write_text("edited")
    role3 = _Role(
        IntegrationReport(build_ok=True, tests_passed=3, tests_failed=0, status_markdown="green"),
        workspace=ws3,
        cases={"com.x.FooTest": {"c": ""}},
    )
    asyncio.run(
        build_integration(
            role3, ledger3, preflight=_Done(Baseline(failed=["com.x.FooTest#c"], source="surefire"))
        ).invoke_async(TASK)
    )
    assert ledger3[TEST_REPAIRS_KEY]["unrelated"] == [
        "com.x.FooTest#c"
    ], "a policy violation, named"


def test_the_classification_records_whether_the_integration_pass_reported(tmp_path: Path) -> None:
    """The `test_repairs` record says whether an `IntegrationReport` stood behind it: a
    classification run against a text-only result must not have its `none` read as a verdict."""
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    baseline = _baseline()
    ledger[BASELINE_KEY] = baseline.as_dict()
    role = _Role(
        IntegrationReport(build_ok=True, tests_passed=3, tests_failed=0, status_markdown="ok")
    )
    asyncio.run(build_integration(role, ledger, preflight=_Done(baseline)).invoke_async(TASK))
    assert ledger[TEST_REPAIRS_KEY]["integration_report"] == "present"
    assert "integration_report" not in ledger, "the ledger key names only a missing report"
    # a text-only result: the frame's report, the classification still recorded, the record says so
    ledger2 = new_run(settings, "r2")
    ledger2[BASELINE_KEY] = baseline.as_dict()
    _record_plan(
        ledger2,
        [
            {
                "test": "com.x.BarTest#b",
                "related_file": "svc/src/main/java/com/x/Foo.java",
                "reason": "r",
            }
        ],
    )
    result = asyncio.run(
        build_integration(
            _TextRole("Let me look at it."), ledger2, preflight=_Done(baseline)
        ).invoke_async(TASK)
    )
    repairs = ledger2[TEST_REPAIRS_KEY]
    assert repairs["integration_report"] == "missing" and repairs["source"] == "report"
    assert repairs["declared"][0]["test"] == "com.x.BarTest#b"
    assert ledger2["integration_report"] == "missing"
    payload = json.loads(payload_of(result.results["integration"]))
    assert "returned no IntegrationReport" in payload["did_not_finish"]
    events = [e for e in read_trace(ledger2) if e.get("node") == TEST_REPAIRS_NODE]
    assert len(events) == 1 and events[0]["integration_report"] == "missing"


class _TextRole:
    """An Executer stand-in that answers prose and no `structured_output`."""

    def __init__(self, text: str) -> None:
        self.text = text

    async def invoke_async(self, task: Any, invocation_state: Any = None, **kwargs: Any) -> Any:
        return AgentResult(
            stop_reason="end_turn",
            message=Message(role="assistant", content=[ContentBlock(text=self.text)]),
            metrics=EventLoopMetrics(),
            state={},
            structured_output=None,
        )


def test_without_a_preflight_the_frame_is_unchanged(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    report = IntegrationReport(build_ok=True, tests_passed=1, tests_failed=0, status_markdown="ok")
    role = _Role(report)
    node = build_integration(role, ledger)
    assert node.preflight is None
    asyncio.run(node.invoke_async([{"text": "go"}], invocation_state={}))
    assert role.seen == [[{"text": "go"}]], "no block appended"
    assert TEST_REPAIRS_KEY not in ledger
    assert not [e for e in read_trace(ledger) if e.get("node") == TEST_REPAIRS_NODE]
    # A preflight that measured nothing: no block, no classification, the build reported unchanged.
    role = _Role(report)
    asyncio.run(
        build_integration(role, ledger, preflight=_Done(None)).invoke_async([{"text": "go"}])
    )
    assert role.seen == [[{"text": "go"}]] and TEST_REPAIRS_KEY not in ledger
