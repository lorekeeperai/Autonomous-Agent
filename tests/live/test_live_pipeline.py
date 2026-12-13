"""One end-to-end run against real Bedrock and a real Lorekeeper corpus.

Skipped unless `-m live` is requested (`pytest.ini` carries `-m "not live"` in `addopts` for exactly
that reason). Costs money and needs an ingested hyperspace.

No sandbox container is required: `roles.factory.build_roles` builds the Executer — the only role with
a sandbox — only when `settings.implement_code` is true, and `graph.build_graph` has no Executer node
for a plan-only run. The run here is plan-only, so `AA_SANDBOX_CONTAINER` is irrelevant to it.

There is no implementing variant: `AA_IMPLEMENT_CODE=1` would add a second live run of the whole
pipeline plus a container build-and-test stage. The implement branch is covered end to end with role
stand-ins in `tests/integration/test_graph_routing.py`, which exercises the same graph, the same
gates and the same path verification without a real model.
"""

import os
from pathlib import Path

import pytest

from autonomous_agent.cli import run_pipeline
from autonomous_agent.config import Settings
from autonomous_agent.grounding.lorekeeper import (
    list_repositories_via,
    lorekeeper_client,
    preflight,
)
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import build_roles
from autonomous_agent.triggers.base import Seed

pytestmark = pytest.mark.live

#: The three documents a run delivers, in both roots.
DOCUMENTS = ("requirements.md", "design.md", "tasks.md")


def _simplest_safest(interrupt: object) -> str:
    """A live smoke run has no human at the keyboard, so take option 1 if it ever asks.

    In autonomous mode (the default) `resolve_gap` never interrupts, so this should not be called.
    """
    return "1"


async def test_toy_requirement_runs_end_to_end(tmp_path: Path) -> None:
    """The whole pipeline against real models: three documents, in both roots, and one ending.

    `AA_IMPLEMENT_CODE` is pinned off rather than inherited from the environment, so the cost and the
    shape of this run do not depend on whoever's shell invoked it — see the module docstring.
    """
    settings = Settings.from_env(
        {
            **os.environ,
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "0",
        }
    )
    assert settings.implement_code is False, "this smoke is deliberately plan-only"
    client = lorekeeper_client(settings)
    with client:
        tools = client.list_tools_sync()
        preflight(tools, lambda: list_repositories_via(client))
        seed = Seed(
            prompt="Add a read-only endpoint that reports how many campaigns exist.",
            source="cli",
            reference="live-smoke",
        )
        ledger = new_run(settings, "live-smoke")
        roles = build_roles(settings, lorekeeper_tools=tools, ledger=ledger)
        ledger = await run_pipeline(
            seed, roles, settings, "live-smoke", _simplest_safest, ledger=ledger
        )

    run_dir = Path(ledger["run_dir"])
    artifacts_dir = Path(ledger["artifacts_dir"])
    halted = (run_dir / "HALT.md").exists()
    completed = (run_dir / "status.md").exists()
    # The pipeline's hard floor, asserted first: whatever a live model produced, the run ended in
    # exactly one of its two legal outcomes and said so on disk.
    assert completed != halted, f"status.md={completed} HALT.md={halted}"
    if halted:
        # A live gate may legitimately refuse a live model's artifact. That is a pass for this test —
        # the reason is printed so the operator who paid for the run can read it.
        pytest.skip(
            f"the run halted, which is a legal outcome:\n{(run_dir / 'HALT.md').read_text()}"
        )
    for name in DOCUMENTS:
        assert (run_dir / name).read_text().strip(), f"{name} is empty in the run directory"
        assert (artifacts_dir / name).read_text().strip(), f"{name} is empty in the artifacts dir"
