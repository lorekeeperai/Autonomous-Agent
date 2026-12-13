"""Interactive mode must not proceed until an option is chosen.

Both modes of the Business Agent share one branch in `roles/gap.py`, and `cli.drive` holds the
guarantee this file tests: the graph is only re-invoked once *every* raised interrupt has a response,
so nothing continues on an unresolved gap.
"""

from pathlib import Path
from typing import Any

import pytest
from strands.hooks import BeforeNodeCallEvent, HookProvider, HookRegistry
from strands.multiagent import GraphBuilder, Status

from autonomous_agent.cli import drive
from autonomous_agent.graph import build_graph
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.base import FunctionNode
from tests.integration.test_graph_routing import build_settings, role_nodes

pytestmark = pytest.mark.integration


async def test_a_run_with_no_interrupts_completes_without_responses(tmp_path: Path) -> None:
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "r1")
    roles = role_nodes()
    graph = build_graph(roles, ledger, settings)

    asked: list[object] = []

    def respond(interrupt: object) -> str:
        asked.append(interrupt)
        return "1"

    result = await drive(graph, "prompt", ledger, respond)
    assert result.status != Status.INTERRUPTED
    assert asked == []


async def test_drive_surfaces_interrupts_and_resumes_once_responded(tmp_path: Path) -> None:
    """The real interrupt test: drive() must pause on an interrupt, surface it to respond, and resume."""
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "r2")

    first_node = FunctionNode(lambda task, state: {"output": "first"}, name="first")
    second_node = FunctionNode(lambda task, state: {"output": "second"}, name="second")

    class InterruptHook(HookProvider):
        def __init__(self) -> None:
            self.fired = False

        def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
            registry.add_callback(BeforeNodeCallEvent, self._handle_before_node_call)

        def _handle_before_node_call(self, event: BeforeNodeCallEvent) -> None:
            if event.node_id == "second" and not self.fired:
                self.fired = True
                event.interrupt(
                    "test-interrupt",
                    reason={
                        "gap": "test gap",
                        "options": [
                            {"id": "simplest_safest", "label": "Option 1", "detail": "simple"},
                            {"id": "enhanced", "label": "Option 2", "detail": "enhanced"},
                            {"id": "user_choice", "label": "Choose your own", "detail": "type it"},
                        ],
                    },
                )
                event.cancel_node = True

    hook = InterruptHook()
    builder = GraphBuilder()
    builder.add_node(first_node, "first")
    builder.add_node(second_node, "second")
    builder.add_edge("first", "second")
    builder.set_entry_point("first")
    builder.set_hook_providers([hook])
    graph = builder.build()

    asked: list[object] = []
    responses_given: list[str] = []

    def respond(interrupt: object) -> str:
        asked.append(interrupt)
        choice = "1"
        responses_given.append(choice)
        return choice

    result = await drive(graph, "start", ledger, respond)

    assert len(asked) == 1, "drive must surface exactly one interrupt to the respond callable"
    assert len(responses_given) == 1, "respond must be called exactly once"
    assert result.status != Status.INTERRUPTED, "drive must resume and complete after response"
    assert hook.fired, "the interrupt hook must have fired"
    interrupt_obj = asked[0]
    assert hasattr(interrupt_obj, "reason")
    assert interrupt_obj.reason["gap"] == "test gap"
    assert len(interrupt_obj.reason["options"]) == 3
