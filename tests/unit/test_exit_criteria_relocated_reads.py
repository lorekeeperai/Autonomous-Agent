"""*Relocated reads*, end to end: five checks, run together."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import activity
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_RELOCATED,
    Reach,
    contaminating_calls,
    outside_reach_trace,
    reach_summary,
)
from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes.terminal import GUARDRAIL_HEADING, build_run_report
from tests.harness.arm_isolation_support import _attempt, _result, _Run
from tests.unit.test_terminal_nodes import _design_gate, _ledger, _req_gate, _task, _task_gate

JAIL = "resolves outside the run workspace"
TAIL = "ts-order-service/src/main/java/order/A.java"


def _workspace(root: Path, *, twin: bool = False) -> Path:
    ws = root / "wt-x-1"
    (ws / TAIL).parent.mkdir(parents=True)
    (ws / TAIL).write_text("class A {}\n", encoding="utf-8")
    if twin:
        other = ws / "ts-order-other-service" / "src" / "main" / "java" / "other" / "A.java"
        other.parent.mkdir(parents=True)
        other.write_text("class A {}\n", encoding="utf-8")
    return ws


def _guard(ws: Path, ledger: dict[str, Any] | None = None) -> Guardrail:
    return Guardrail(
        role="developer[S-6]", allowed_tools={"file_editor"}, workspace=ws, ledger=ledger
    )


async def test_exit_criteria_relocated_reads(tmp_path: Path) -> None:
    # (1) a `file_editor view` of `/workspace/<tail>` is rewritten to the workspace file, one event lands
    ws = _workspace(tmp_path / "one")
    run_dir = tmp_path / "one" / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {
        "run_dir": str(run_dir),
        activity.ACTIVITY_KEY: {"developer[S-6]": {activity.TOOL_CALLS_ATTEMPTED: 3}},
    }
    guard = _guard(ws, ledger)
    out = guard.check_call("file_editor", {"command": "view", "path": f"/workspace/{TAIL}"})
    assert out["path"] == str(ws / TAIL)
    events = read_trace(ledger)
    assert [e["phase"] for e in events] == ["relocated"]
    assert events[0]["node"] == "guardrail" and events[0]["seq"] == 3 and events[0]["to"] == TAIL

    # (2) a `file_editor create` of the same outside path is still refused with the jail's words
    with pytest.raises(GuardrailViolation, match=JAIL):
        guard.check_call(
            "file_editor", {"command": "create", "path": f"/workspace/{TAIL}", "file_text": "x"}
        )

    # (3) no match inside -> the jail's words; two matches -> refused naming both, not the jail's words
    with pytest.raises(GuardrailViolation, match=JAIL):
        guard.check_call("file_editor", {"command": "view", "path": "/nowhere/Missing.java"})
    twins = _workspace(tmp_path / "two", twin=True)
    with pytest.raises(GuardrailViolation) as caught:
        _guard(twins).check_call("file_editor", {"command": "view", "path": "/nowhere/A.java"})
    assert "matches 2 files inside it" in str(caught.value) and JAIL not in str(caught.value)
    assert TAIL in str(caught.value)
    assert len(read_trace(ledger)) == 1, "a refusal writes no relocation"

    # (4) the audit reads the attempt and its relocation as benign
    run = _Run(tmp_path / "audit", arm="x")
    raw = str(run.runs / "smoketest-task-v1-20092026T1303" / "wt-x-1" / TAIL)
    trace = run.trace(
        _attempt("file_editor", 12, role="developer[S-6]", command="view", path=raw),
        json.dumps(
            {
                "node": "guardrail",
                "phase": "relocated",
                "role": "developer[S-6]",
                "tool": "file_editor",
                "command": "view",
                "from": raw,
                "to": TAIL,
                "seq": 12,
            }
        ),
        _result("file_editor", 12, role="developer[S-6]", ok=True),
    )
    reaches = outside_reach_trace(trace, run.worktree)
    assert reaches == (Reach(CHANNEL_RELOCATED, raw, 1),)
    assert contaminating_calls(reaches) == 0
    assert reach_summary(reaches) == "no contaminating reach; benign: relocated×1"

    # (5) status.md renders the section for a ledger whose trace holds one event, and not otherwise
    for name, relocated in (("with", True), ("without", False)):
        led = _ledger(tmp_path / name)
        _req_gate(led, "R1")
        _design_gate(led, {"S1": ["R1"]})
        _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
        if relocated:
            append_trace(led, {**events[0]})
        await build_run_report(led).invoke_async("{}", led)
        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert (GUARDRAIL_HEADING in status) is relocated
        assert ("**Relocated reads:** 1" in status) is relocated
