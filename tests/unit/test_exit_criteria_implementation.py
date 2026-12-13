"""End-to-end test of code implementation and build verification.

One test, one claim: the implementing graph contains `executer` and the plan-only graph does not; an
`IntegrationNode` whose agent raises returns a completed node result carrying a did-not-finish
`IntegrationReport` instead of raising; `path_findings` reports a path outside the workspace as
unverified.

The detailed mechanics live in `tests/unit/test_integration_node.py` and `tests/unit/test_workspace.py`;
this file holds only the summary claim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from strands.multiagent.base import Status

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Implementation, IntegrationReport
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.base import FunctionNode, payload_of
from autonomous_agent.nodes.integration import INTEGRATION_NODE, IntegrationNode, build_integration
from autonomous_agent.nodes.workspace import path_findings

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _settings(tmp_path: Path, *, implement_code: bool) -> Settings:
    """Both configuration sources pinned: `implement_code` is the subject of the shape check."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
            "AA_FAN_OUT_DEVELOPERS": "0",
        }
    )


def _stub(name: str) -> FunctionNode:
    return FunctionNode(lambda task, state: {"node": name}, name=name)


def _graph(tmp_path: Path, *, implement_code: bool) -> Any:
    settings = _settings(tmp_path, implement_code=implement_code)
    roles = RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=_stub("executer") if implement_code else None,
        developer_factory=None,
    )
    return build_graph(roles, new_run(settings, f"exit-criteria-{int(implement_code)}"), settings)


class _FailingRole:
    """A minimal stand-in whose `invoke_async` always raises."""

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        raise RuntimeError("test: the executer stage failed")


def _ledger(tmp_path: Path) -> Any:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "workspace").mkdir(parents=True)
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "implement_code": True,
    }


def _implementation(**overrides: object) -> Implementation:
    fields: dict[str, object] = {
        "requirement_ids": ["R-1"],
        "tests_added": ["t.py"],
        "test_command": "pytest -q",
    }
    fields.update(overrides)
    return Implementation.model_validate(fields)


# ---------------------------------------------------------------------------
# The end-to-end test
# ---------------------------------------------------------------------------


async def test_exit_criteria_implementation_executer_frame_and_paths(tmp_path: Path) -> None:
    """Checks the executer delta, the frame, and the path check.

    Three assertions in one test because they form one claim:

    1. The implementing graph contains `executer`; the plan-only graph does not.
    2. An `IntegrationNode` whose role raises returns a COMPLETED result carrying a did-not-finish
       `IntegrationReport` (not the exception).
    3. `path_findings` reports a path outside the workspace as unverified.
    """

    # 1. Graph shape: executer appears only in the implementing graph.
    plan_only = _graph(tmp_path, implement_code=False)
    implementing = _graph(tmp_path, implement_code=True)

    assert INTEGRATION_NODE not in set(
        plan_only.nodes
    ), "plan-only graph must not contain the executer node"
    assert INTEGRATION_NODE in set(
        implementing.nodes
    ), "implementing graph must contain the executer node"

    # 2. Frame: a raising role yields a COMPLETED result with a did-not-finish report.
    led = _ledger(tmp_path)
    node: IntegrationNode = build_integration(_FailingRole(), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert (
        result.status is Status.COMPLETED
    ), "a FAILED result is dropped by _build_node_input; only COMPLETED reaches run_report"
    assert INTEGRATION_NODE in result.results
    assert result.results[INTEGRATION_NODE].status is Status.COMPLETED

    report = IntegrationReport.model_validate_json(payload_of(result.results[INTEGRATION_NODE]))
    assert (
        report.did_not_finish is not None
    ), "did_not_finish must name the reason the stage did not finish"
    assert report.build_ok is False
    assert report.compiled is None, "the stage never observed compilation"
    assert report.workspace_present is None

    # 3. Path check: a path outside the workspace is reported as unverified.
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")

    impl = _implementation(files_added=[str(outside)], tests_added=["t.py"])
    findings = path_findings(workspace, impl)

    assert str(outside) in findings, "a path outside the workspace must appear as a finding"
    assert (
        "workspace" in findings[str(outside)].lower()
    ), f"the finding message must mention the workspace; got: {findings[str(outside)]!r}"
