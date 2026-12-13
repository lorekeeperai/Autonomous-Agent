"""Multirepo runs on AgentCore, end to end. One test, four assertion blocks: the estate
inventory, the root
symlink refusal, the start-repository seed, the `flow_facts` storage repos and shell time.
Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.grounding.prefetch import start_repository_name
from autonomous_agent.guardrails.hooks import root_link_violation
from autonomous_agent.harness import flow_facts
from autonomous_agent.nodes.diff import changed_paths
from tests.unit.test_diff_estate_mode import _estate
from tests.unit.test_flow_facts_multirepo import TASK, _jsonl, _run


def test_exit_criteria_agentcore_multirepo_findings(tmp_path: Path) -> None:
    # Two clones with one change each give exactly those two prefixed paths.
    root = _estate(tmp_path)
    assert changed_paths(root) == ["scratch/peer/src/B.java", "start/src/A.java"]

    # A story child's root link is refused; the integration pass is unrestricted.
    scope = ("peer/src/",)
    why = root_link_violation("ln -s scratch/peer peer", scope, cwd="/workspace")
    assert why is not None and "symbolic link at the workspace root" in why
    assert root_link_violation("ln -s scratch/peer peer", None, cwd="/workspace") is None

    # A members root seeds its start repository, not its own directory name.
    assert start_repository_name(root) == "start"

    # Landed entries carry repos; shell time is summed per role.
    run = _run(tmp_path / "run")
    trace = [
        {
            "node": "efs",
            "phase": "landed",
            "role": "developer[S-1]",
            "patch": "/p",
            "applied": True,
            "files": 1,
            "repos": [{"repo": "svc-a", "applied": True, "files": 1}],
        },
        {
            "node": "tool",
            "phase": "result",
            "role": "developer[S-1]",
            "seq": 1,
            "tool": "sandbox_shell",
            "elapsed_s": 2.5,
        },
    ]
    _jsonl(run / "aa-runs" / f"{TASK}-x-1" / "trace.jsonl", trace)
    x = flow_facts.collect(run)["x"]
    assert x["storage"]["landed"][0]["repos"] == [{"repo": "svc-a", "applied": True, "files": 1}]
    assert x["shell_time"]["developer[S-1]"]["calls"] == 1
    assert x["shell_time"]["developer[S-1]"]["seconds"] == 2.5
