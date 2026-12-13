"""The role node whose Agent runs in a container.

`ContainedRole` is `SegmentedAuthor`'s shape applied to containment: a `MultiAgentBase` substituted for
the role's Agent at the same `add_node` line in `graph.build_graph`, with the same node id, so the
graph, its edges and `execution_order` are byte-identical to the in-process build - **no new node,
edge, name, payload key, halt reason or exit code**. Inside, one `dispatcher.ContainedAgent` launch:
the container writes the artifact, the stand-in hands back the `AgentResult` an in-process Agent would
have returned, and `node_result` renders it for the gate exactly as `payload_of` would have. A
container that produced no usable artifact raises `ContainerFailed` (a `RuntimeError`), which is the
node's existing `pipeline_error` halt - the Executer is not wrapped here but by `nodes/integration.py`,
whose `unfinished` report stands.

The hand-off document the role's own `NodeInputRecorder` would have written on the host
(`business_to_sa.md` for the Architect, `sa_to_dev.md` for the single Developer) is written here
through `handoffs.record_node_input`, `DevPool`'s route, because the in-container recorder writes
under `/agent/handoffs/` and the run directory's copy is the one the report and the flow document
read.

`record_in_process` is the visible fallback: a `RoleNodes` without a
dispatcher - a stand-in graph in a test, the ledger-less dry run - runs in process whatever
`contained_roles` says, and the graph records that once rather than refusing or staying silent.
"""

from __future__ import annotations

from typing import Any

from strands.multiagent.base import MultiAgentBase, MultiAgentResult

from autonomous_agent.activity import log_audit_event
from autonomous_agent.handoffs import record_node_input
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes import stage_keep
from autonomous_agent.nodes.base import node_result, usage_counts
from autonomous_agent.nodes.stage_retry import run_stage

#: The trace node every container transition is recorded under, and its phases (`docs/architecture.md`
#: §`trace.jsonl`). `in_process` is written by `graph.build_graph`, once, when the switch is on and
#: the `RoleNodes` carries no dispatcher; `swept` by the dispatcher's run-end sweep.
CONTAINER_NODE = "container"
PHASE_LAUNCHED = "launched"
PHASE_EXITED = "exited"
PHASE_KILLED = "killed"
PHASE_TIMEOUT = "timeout"
PHASE_SWEPT = "swept"
PHASE_IN_PROCESS = "in_process"
IN_PROCESS_WHY = (
    "contained_roles is on but the RoleNodes carries no dispatcher; the roles run in process"
)


def record_in_process(ledger: RunLedger | None, why: str = IN_PROCESS_WHY) -> None:
    """One `container`/`in_process` event: the switch was on and nothing was contained. Never raises."""
    log_audit_event(ledger, {"node": CONTAINER_NODE, "phase": PHASE_IN_PROCESS, "why": why})


class ContainedRole(MultiAgentBase):
    """One role node backed by a container launch. See the module docstring."""

    def __init__(
        self,
        agent: Any,
        name: str,
        ledger: RunLedger | None,
        *,
        filename: str | None = None,
        prompt_file: str | None = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.name = name
        self.ledger = ledger
        self.filename = filename
        self.prompt_file = prompt_file

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        if self.filename and self.prompt_file and self.ledger is not None:
            record_node_input(
                self.ledger, task, filename=self.filename, prompt_file=self.prompt_file
            )

        async def launch(handed: Any) -> Any:
            return await self.agent.invoke_async(
                handed, invocation_state=dict(invocation_state or {})
            )

        # A design stage ended by a model-service error is launched once more - a new container
        # or session - with the role's earlier research digests after its task, and with the
        # sketch and the detail batches the failed launch left in its agent directory
        # (`nodes/stage_keep`), which the next launch is handed in its ledger stash.
        result = await run_stage(
            self.name,
            self.ledger,
            task,
            launch,
            kept=lambda: stage_keep.resume(
                self.ledger, self.name, agent_dir=failed_agent_dir(self.agent)
            ),
        )
        usage = usage_counts(
            getattr(getattr(self.agent, "event_loop_metrics", None), "accumulated_usage", None)
        )
        artifact = getattr(result, "structured_output", None)
        payload: Any = artifact if artifact is not None else _message_text(result)
        return node_result(self.name, payload, usage=usage)


def failed_agent_dir(agent: Any) -> Any:
    """The agent directory of the stand-in's last launch: its outcome's, else the one the
    dispatcher computes for its spec; `None` when neither says. Never raises."""
    try:
        outcome = getattr(agent, "last_outcome", None)
        found = getattr(outcome, "agent_dir", None)
        if found is not None:
            return found
        dispatcher, spec = getattr(agent, "_dispatcher", None), getattr(agent, "spec", None)
        if dispatcher is not None and spec is not None:
            return dispatcher.agent_dir_for(spec)
    except Exception:  # noqa: BLE001 - an unknown directory is nothing kept
        return None
    return None


def build_contained_role(
    agent: Any,
    name: str,
    ledger: RunLedger | None,
    *,
    filename: str | None = None,
    prompt_file: str | None = None,
) -> ContainedRole:
    """`graph.py`'s constructor, at the `add_node` line."""
    return ContainedRole(agent, name, ledger, filename=filename, prompt_file=prompt_file)


def _message_text(result: Any) -> str:
    message = getattr(result, "message", None)
    content = message.get("content", []) if isinstance(message, dict) else []
    return "".join(
        str(block["text"]) for block in content if isinstance(block, dict) and "text" in block
    )
