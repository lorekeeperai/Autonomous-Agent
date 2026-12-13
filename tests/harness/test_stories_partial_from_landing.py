"""`stories_partial` counts a story whose patch did not land.

An `efs/landed applied: false` is recorded by the AgentCore dispatcher under `ledger["partial"]
["landing"]`; the harness's completion reading counts those stories as partial and the trial as not
complete, whatever the delivery account ticked. No AWS call.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.agent_protocol import KIND_CHILD, AgentSpec
from autonomous_agent.config import Settings
from autonomous_agent.harness.abx_harness import COMPLETION_FROM_LEDGER, delivery_completion
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.delivery import DELIVERY_ACCOUNT_KEY
from autonomous_agent.nodes.dev_pool import PARTIAL_KEY
from extensions.agentcore.dispatcher import AgentCoreDispatcher
from tests.unit.dump_keys import named


class _NoSessions:
    """A session client nothing calls: `land` touches no session."""

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = ""
    ) -> Mapping[str, Any]:
        raise AssertionError("no session is invoked")

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "") -> None:
        raise AssertionError("no session is stopped")


def _account(**overrides: int) -> dict[str, Any]:
    account: dict[str, Any] = {
        "built": 2,
        "partial": 0,
        "not_built": 0,
        "tasks_done": 4,
        "tasks_total": 4,
        "deviations": 0,
    }
    account.update(overrides)
    return account


def test_applied_false_counts_a_partial_story(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    ledger = new_run(settings, "run-1")
    d = AgentCoreDispatcher(settings, ledger, client=_NoSessions(), runtime_arns={})
    agent_dir = tmp_path / "agents" / "child-S-2-1"
    agent_dir.mkdir(parents=True)
    spec = AgentSpec(kind=KIND_CHILD, role="developer", label="developer[S-2]", story="S-2")
    assert d.land(agent_dir, spec)["applied"] is False, "no story.patch: an `applied: false`"
    landing = ledger[PARTIAL_KEY]["landing"]
    # The entry says which attempt of the story it is.
    want = {"story": "S-2", "error": "no story.patch", "attempt": 1}
    assert len(landing) == 1 and named(landing[0], want) == want

    # Every task ticked by the account, and still a partial story and not complete.
    ledger[DELIVERY_ACCOUNT_KEY] = _account()
    completion = delivery_completion(ledger, None)
    assert completion.source == COMPLETION_FROM_LEDGER
    assert completion.stories_partial is not None and completion.stories_partial >= 1
    assert completion.complete is False

    # A ledger without the key has no partial story.
    plain = delivery_completion({DELIVERY_ACCOUNT_KEY: _account()}, None)
    assert plain.complete is True and plain.stories_partial == 0
