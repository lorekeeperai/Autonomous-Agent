"""A Guardrail refusal of a host shell command is counted as a refusal, not as a tool error of
another kind.

The guards of the host-side roles are built with the ledger, so their soft refusals are written
as `guardrail`/`refused` events, and the dump reads the host shell tool as a shell. The refusal
event carries the label the role's tool events carry, so the two pair by `(role, seq)`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent import activity
from autonomous_agent.guardrails.hooks import RULE_FIND, Guardrail
from autonomous_agent.harness import flow_facts
from autonomous_agent.roles.factory import build_roles
from tests.unit.test_roles import _guardrail_of, _run

LABEL = "design_role"
WHY = (
    "role designer may not search the whole filesystem (`find /`, rule `find`): it walks every "
    "mount; search the workspace"
)


def _ledger(tmp_path: Path, seq: int) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir()
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {LABEL: {activity.TOOL_CALLS_ATTEMPTED: seq}},
    }


def _refused_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    trace = Path(ledger["run_dir"]) / "trace.jsonl"
    lines = trace.read_text(encoding="utf-8").splitlines() if trace.exists() else []
    return [e for e in map(json.loads, lines) if e.get("phase") == "refused"]


def test_a_refused_host_command_leaves_a_refusal_event_under_the_roles_label(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path, seq=7)
    guard = Guardrail(
        role="designer",
        trace_role=LABEL,
        allowed_tools={"bash"},
        workspace=None,
        soft=True,
        ledger=ledger,
    )
    event = SimpleNamespace(
        tool_use={"name": "bash", "input": {"command": "find / -name notes.md"}},
        selected_tool=object(),
        cancel_tool=False,
    )
    guard._before_tool_call(event)
    # The model reads the role's name in the sentence ...
    assert isinstance(event.cancel_tool, str) and event.cancel_tool.startswith("role designer ")
    # ... and the trace holds the refusal under the label and attempt number of the tool events.
    (refused,) = _refused_events(ledger)
    assert refused["node"] == "guardrail" and refused["rule"] == RULE_FIND
    assert refused["role"] == LABEL and refused["seq"] == 7 and refused["tool"] == "bash"
    assert refused["hard"] is False


def test_a_guard_without_a_trace_role_records_under_its_own_role(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, seq=2)
    guard = Guardrail(role=LABEL, allowed_tools={"bash"}, workspace=None, soft=True, ledger=ledger)
    assert guard.trace_role == LABEL
    event = SimpleNamespace(
        tool_use={"name": "bash", "input": {"command": "find / -name notes.md"}},
        selected_tool=object(),
        cancel_tool=False,
    )
    guard._before_tool_call(event)
    (refused,) = _refused_events(ledger)
    assert refused["role"] == LABEL and refused["seq"] == 2


def test_the_host_side_roles_guards_write_to_the_run(tmp_path: Path) -> None:
    settings, ledger = _run(tmp_path)
    roles = build_roles(
        settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False, soft_guardrails=True
    )
    for label, agent in (
        ("business", roles.business),
        ("architect_design", roles.architect_design),
    ):
        guard = _guardrail_of(agent)
        assert guard.ledger is ledger, label
        assert guard.trace_role == label, label


# --- the dump -------------------------------------------------------------------------------------


def _result(seq: int, **fields: Any) -> dict[str, Any]:
    return {"node": "tool", "phase": "result", "role": LABEL, "seq": seq, "tool": "bash", **fields}


def _trace(tmp_path: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    x_dir = tmp_path / "x"
    x_dir.mkdir()
    text = "".join(json.dumps(event) + "\n" for event in events)
    (x_dir / "trace.jsonl").write_text(text, encoding="utf-8")
    trace = flow_facts._trace(x_dir)
    assert trace is not None
    return trace


def test_a_refused_host_command_is_in_the_refusal_count_with_its_rule(tmp_path: Path) -> None:
    trace = _trace(
        tmp_path,
        [
            {
                "node": "guardrail",
                "phase": "refused",
                "role": LABEL,
                "seq": 7,
                "tool": "bash",
                "rule": "find",
                "command": "find / -name notes.md",
            },
            _result(7, ok=False, error=WHY),
            _result(8, ok=True, exit_code=0),
        ],
    )
    assert trace["refused"]["count"] == 1
    assert trace["refused"]["events"][0]["rule"] == "find"
    assert trace["refused_by_rule"] == {"find": 1}
    assert trace["tool_errors"]["by_kind"] == {flow_facts.KIND_REFUSED: 1}
    assert trace["tool_errors"]["events"][0]["kind"] == flow_facts.KIND_REFUSED


def test_a_failing_host_command_stays_a_tool_error(tmp_path: Path) -> None:
    trace = _trace(
        tmp_path,
        [
            _result(3, ok=False, exit_code=2, error="grep: no such file"),
            _result(4, ok=True, exit_code=0),
        ],
    )
    assert trace["refused"]["count"] == 0
    assert trace["tool_errors"]["count"] == 1
    assert trace["tool_errors"]["by_kind"] == {flow_facts.KIND_NON_ZERO_EXIT: 1}


def test_another_tools_failure_keeps_its_kind() -> None:
    assert flow_facts._tool_kind("bash") == "shell"
    assert flow_facts._tool_kind("sandbox_shell") == "shell"
    assert flow_facts._tool_kind("dispatch_research") == "other"
