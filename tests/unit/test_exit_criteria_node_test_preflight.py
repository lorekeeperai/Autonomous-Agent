"""The Node test preflight installs the repository's own dependencies.

A Node repository runs no test before `npm ci` writes its `node_modules` (`ts-node: not found`). The
preflight prompt's *install nothing* holds for Maven, which resolves offline from the run's snapshot;
for Node the preflight installs inside each repository.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.test_preflight import (
    PREFLIGHT_TASK,
    TEST_PREFLIGHT_PROMPT,
    TestPreflight,
    preflight_prompt,
    preflight_task,
)
from autonomous_agent.roles.factory import build_roles
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = Path(__file__).resolve().parents[2]


def _settings(tmp_path: Path, **extra: str) -> Settings:
    """Both configuration sources pinned (`tests/unit/test_roles.py`'s rule), the toolchain from `extra`."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_FAN_OUT_DEVELOPERS": "0",
            **extra,
        }
    )


class _Agent:
    tool_names = ("sandbox_shell", "sandbox_file_editor")

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def invoke_async(self, task: str, **_: Any) -> Any:
        self.calls.append(task)
        raise RuntimeError("stop after the call")


def test_exit_criteria_node_test_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # --- 1. Maven byte for byte ----------------------------------------------------------------------
    assert preflight_prompt(MAVEN) == TEST_PREFLIGHT_PROMPT
    assert preflight_task(MAVEN) == PREFLIGHT_TASK

    # --- 2. the Node prompt: install inside each repository, only node_modules, the Node id shape -----
    node = preflight_prompt(NODE)
    for needle in (
        "npm ci",
        "npm install",
        "yarn install --immutable",
        "node_modules",
        "<repo>::<suite>::<test name>",
        "npm run test:unit",
        "install nothing globally",
        "Change no tracked file",
    ):
        assert needle in node, needle
    assert "install nothing." not in node and "Class#method" not in node
    task = preflight_task(NODE)
    assert "node_modules" in task and "Do not modify any tracked file" in task

    # --- 3. the runner sends its task ------------------------------------------------------------------
    settings = _settings(tmp_path / "s", AA_IMPLEMENT_CODE="1")
    ledger = new_run(settings, "r1")
    workspace = tmp_path / "workspace"
    (workspace / "central-ledger").mkdir(parents=True)
    (workspace / "central-ledger" / "package.json").write_text("{}\n", encoding="utf-8")
    agent = _Agent()
    runner = TestPreflight(agent, ledger, workspace=workspace, task=task)
    asyncio.run(runner._run())
    assert agent.calls == [task]
    default = TestPreflight(_Agent(), ledger, workspace=workspace)
    asyncio.run(default._run())
    assert default.agent.calls == [PREFLIGHT_TASK]

    # --- 4. the factory picks by the run's toolchain ----------------------------------------------------
    node_settings = _settings(tmp_path / "n", AA_IMPLEMENT_CODE="1", AA_TOOLCHAIN="node")
    roles = build_roles(
        node_settings,
        lorekeeper_tools=[],
        ledger=new_run(node_settings, "r2"),
        require_sandbox=False,
    )
    assert roles.test_preflight is not None
    assert roles.test_preflight.agent.system_prompt.endswith(node)
    assert roles.test_preflight.task == task

    # --- 5. the docs ----------------------------------------------------------------------------------
    assert "node_modules" in (ROOT / "docs/gotchas.md").read_text(encoding="utf-8")
