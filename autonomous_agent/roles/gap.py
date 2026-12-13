"""Gap and conflict resolution — the one place the two Business Agent modes differ.

Autonomous takes the simplest and safest option and records it. Interactive raises an interrupt
and the run does not continue until a choice comes back. Same tool, same three options: one
branch, so the modes cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from strands import tool
from strands.types.tools import ToolContext

from autonomous_agent.config import Mode
from autonomous_agent.ledger import RunLedger, append_trace


def format_options(gap: str, simplest_safest: str, enhanced: str) -> dict[str, Any]:
    return {
        "gap": gap,
        "options": [
            {"id": "simplest_safest", "label": "Simplest and safest", "detail": simplest_safest},
            {"id": "enhanced", "label": "Enhanced alternative", "detail": enhanced},
            {
                "id": "user_choice",
                "label": "Choose one of the above, or write your own resolution",
                "detail": "Reply with 1, 2, or the resolution you want.",
            },
        ],
    }


def resolve_gap_autonomous(gap: str, simplest_safest: str, enhanced: str) -> str:
    return simplest_safest


def build_resolve_gap(mode: Mode, ledger: RunLedger | None = None) -> Callable[..., Any]:
    if mode == "autonomous":

        @tool(name="resolve_gap")
        def resolve_gap_autonomous_impl(gap: str, simplest_safest: str, enhanced: str) -> str:
            """Resolve a missing or conflicting requirement.

            Records the assumption to the run trace. The requirement's `assumption` field is the
            agent's responsibility to populate; this tool ensures the decision is auditable.
            """
            resolution = resolve_gap_autonomous(gap, simplest_safest, enhanced)
            if ledger is not None:
                append_trace(
                    ledger,
                    {
                        "node": "resolve_gap",
                        "mode": "autonomous",
                        "gap": gap,
                        "resolution": resolution,
                    },
                )
            return resolution

        return resolve_gap_autonomous_impl

    # Interactive mode
    @tool(name="resolve_gap", context=True)
    def resolve_gap_interactive_impl(
        tool_context: ToolContext, gap: str, simplest_safest: str, enhanced: str
    ) -> str:
        """Resolve a missing or conflicting requirement by asking the user to choose.

        Records the user's choice to the run trace so human decisions are auditable.
        """
        choice = tool_context.interrupt(
            "autonomous-agent-gap", reason=format_options(gap, simplest_safest, enhanced)
        )
        answer = str(choice).strip()
        if answer == "1":
            resolution = simplest_safest
            resolution_type = "option_1_simplest_safest"
        elif answer == "2":
            resolution = enhanced
            resolution_type = "option_2_enhanced"
        else:
            resolution = answer
            resolution_type = "user_custom"

        if ledger is not None:
            append_trace(
                ledger,
                {
                    "node": "resolve_gap",
                    "mode": "interactive",
                    "gap": gap,
                    "resolution_type": resolution_type,
                    "resolution": resolution,
                },
            )

        return resolution

    return resolve_gap_interactive_impl
