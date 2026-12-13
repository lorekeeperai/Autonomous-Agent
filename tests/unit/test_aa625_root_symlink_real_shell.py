"""The root symbolic-link rule, through a real agent loop and a real shell.

The refusal (`root_link_violation`) matters between a model's tool call and the shell. Here a Strands
`Agent` with a scripted model, the product's `Guardrail` as its hook and a `LocalSandbox` over a
temporary workspace runs the vended `sandbox_shell` for real:

* `ln -s scratch/peer peer` - a link at the workspace root - is cancelled before the shell runs: no
  link on disk, the model reads the refusal, one `guardrail`/`refused` event with rule `scope`;
* the same link by absolute paths is refused the same way;
* a link below a repository (`scratch/peer/docs/readme-link`) runs and exists.

It fails if the guard stops refusing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from strands import Agent

from autonomous_agent import activity
from autonomous_agent.guardrails.hooks import RULE_SCOPE, Guardrail
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.sandbox import LocalSandbox
from tests.unit.test_history import RecordingModel

ROLE = "developer[S-1]"
SHELL = "sandbox_shell"


def _shell(tool_use_id: str, command: str) -> dict[str, Any]:
    use = {"id": tool_use_id, "name": SHELL, "input": {"command": command}}
    return {"tool_uses": [use], "stop": "tool_use"}


def _tool_results(messages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """`toolUseId -> toolResult` over a conversation as the model was sent it."""
    found: dict[str, dict[str, Any]] = {}
    for message in messages:
        for block in message.get("content", []):
            if "toolResult" in block:
                found[block["toolResult"]["toolUseId"]] = block["toolResult"]
    return found


def test_a_root_link_is_refused_and_a_link_below_a_repository_runs(tmp_path: Path) -> None:
    workspace = (tmp_path / "workspace").resolve()
    (workspace / "scratch" / "peer" / "src").mkdir(parents=True)
    (workspace / "scratch" / "peer" / "README.md").write_text("peer\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    ledger = {"run_dir": str(run), activity.ACTIVITY_KEY: {ROLE: {}}}

    sandbox = LocalSandbox(working_dir=str(workspace))
    guard = Guardrail(
        role=ROLE,
        allowed_tools={SHELL, "sandbox_file_editor"},
        workspace=workspace,
        container_tools={SHELL, "sandbox_file_editor"},
        container_root=str(workspace),
        build_scope=("scratch/peer/src/",),
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
    )
    below = "mkdir -p scratch/peer/docs && ln -s ../README.md scratch/peer/docs/readme-link"
    model = RecordingModel(
        [
            _shell("t1", "ln -s scratch/peer peer"),
            _shell("t2", f"ln -s {workspace}/scratch/peer {workspace}/peer"),
            _shell("t3", below),
            {"text": "done", "stop": "end_turn"},
        ]
    )
    agent = Agent(
        name=ROLE,
        model=model,
        system_prompt="stand-in",
        tools=[],
        sandbox=sandbox,
        hooks=[guard],
        callback_handler=None,
    )
    assert SHELL in agent.tool_names

    agent("go")

    assert len(model.calls) == 4
    # The filesystem: no link at the root, the one below the repository exists and resolves.
    assert not (workspace / "peer").exists() and not (workspace / "peer").is_symlink()
    link = workspace / "scratch" / "peer" / "docs" / "readme-link"
    assert link.is_symlink() and link.read_text(encoding="utf-8") == "peer\n"
    assert sorted(p.name for p in workspace.iterdir()) == ["scratch"]

    # What the model read back.
    results = _tool_results(model.calls[-1]["messages"])
    for refused, count in (("t1", 1), ("t2", 2)):
        text = json.dumps(results[refused])
        assert results[refused]["status"] == "error"
        assert "may not create a symbolic link at the workspace root (`peer`)" in text
        assert f"refusal {count} of 3" in text
    assert results["t3"]["status"] == "success"

    # The guard's own record and the trace.
    assert guard.soft_refusals == 2
    assert [(r.rule, r.count, r.hard) for r in guard.refusals] == [
        (RULE_SCOPE, 1, False),
        (RULE_SCOPE, 2, False),
    ]
    events = [e for e in read_trace(ledger) if e.get("phase") == activity.PHASE_REFUSED]
    assert [e["rule"] for e in events] == [RULE_SCOPE, RULE_SCOPE]
    assert events[0]["command"] == "ln -s scratch/peer peer" and events[0]["tool"] == SHELL


def test_the_integration_pass_may_link_at_the_root(tmp_path: Path) -> None:
    """Scope `None` - the integration pass - is unrestricted: the same line runs in the same shell."""
    workspace = (tmp_path / "workspace").resolve()
    (workspace / "scratch" / "peer").mkdir(parents=True)
    guard = Guardrail(
        role="developer[integration]",
        allowed_tools={SHELL},
        workspace=workspace,
        container_tools={SHELL},
        container_root=str(workspace),
        build_scope=None,
        soft=True,
        max_soft_refusals=3,
    )
    model = RecordingModel(
        [_shell("t1", "ln -s scratch/peer peer"), {"text": "done", "stop": "end_turn"}]
    )
    agent = Agent(
        name="developer[integration]",
        model=model,
        system_prompt="stand-in",
        tools=[],
        sandbox=LocalSandbox(working_dir=str(workspace)),
        hooks=[guard],
        callback_handler=None,
    )
    agent("go")
    assert (workspace / "peer").is_symlink() and guard.soft_refusals == 0
