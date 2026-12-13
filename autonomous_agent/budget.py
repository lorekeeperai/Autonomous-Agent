"""The run's phase-aware execution budget.

One `RunBudget` per run, bound to the graph and to the ledger. The limit is the ledger's
`execution_budget_s` (`research_dispatch.EXECUTION_BUDGET_KEY`, the one key every reader uses), else
`settings.execution_timeout_seconds`. `extend_to` raises it within the ceiling
(`settings.execution_ceiling_seconds`, default = the budget: no extension unless the launcher allows
one), writes the ledger key, sets the bound graph's `execution_timeout` - Strands reads that attribute
between node batches (`GraphState.should_continue`), so mutating it is how a running graph is extended -
and records `budget/phase`. `budget_for(ledger)` is the module registry nodes reach the run's budget
through, keyed by `ledger["run_id"]`, so no constructor gains an argument.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autonomous_agent.activity import log_audit_event
from autonomous_agent.config import Settings
from autonomous_agent.grounding.research_dispatch import EXECUTION_BUDGET_KEY
from autonomous_agent.ledger import RunLedger

__all__ = [
    "BUDGET",
    "EXECUTION_BUDGET_KEY",
    "PHASE",
    "REMAINING_ENV",
    "RunBudget",
    "budget_for",
    "fanout_budget_s",
]

#: The `budget/phase` event.
BUDGET = "budget"
PHASE = "phase"
#: The remaining budget at launch, in a contained child's environment (seconds).
REMAINING_ENV = "AA_REMAINING_S"

#: `run_id -> RunBudget`; a different ledger object under the same id (a resume) replaces the entry.
_REGISTRY: dict[str, RunBudget] = {}


def fanout_budget_s(depth: int, story_floor_s: int, integration_floor_s: int) -> int:
    """What a fan-out of `depth` dependent levels needs: one story floor per level plus the integration
    pass's floor."""
    return max(0, int(depth)) * int(story_floor_s) + int(integration_floor_s)


class RunBudget:
    """See the module docstring. Never raises from `extend_to` / `ensure_remaining` on a bad ledger."""

    def __init__(
        self, settings: Settings, ledger: RunLedger, *, wall: Callable[[], float] = time.time
    ) -> None:
        self.settings = settings
        self.ledger = ledger
        self._wall = wall
        self.graph: Any = None

    @property
    def limit_s(self) -> int:
        raw = self.ledger.get(EXECUTION_BUDGET_KEY)
        if raw is None:
            return int(self.settings.execution_timeout_seconds)
        return int(raw)

    @property
    def ceiling_s(self) -> int:
        base = int(self.settings.execution_timeout_seconds)
        raw = self.settings.execution_ceiling_seconds
        return max(int(raw) if raw else base, base)

    def elapsed_s(self) -> float:
        started = self.ledger.get("started_at")
        if started is None:
            return 0.0
        return max(0.0, self._wall() - float(started))

    def remaining_s(self) -> float:
        return self.limit_s - self.elapsed_s()

    def bind(self, graph: Any) -> None:
        """Hold `graph` and set its `execution_timeout` to the current limit."""
        self.graph = graph
        graph.execution_timeout = self.limit_s

    def extend_to(self, seconds: float, reason: str) -> dict[str, Any]:
        """New limit = `min(max(limit, seconds), ceiling)`; never shrinks. Returns the event written."""
        limit = self.limit_s
        elapsed = self.elapsed_s()
        new = max(limit, min(max(limit, math.ceil(seconds)), self.ceiling_s))
        self.ledger[EXECUTION_BUDGET_KEY] = new
        if self.graph is not None:
            self.graph.execution_timeout = new
        event = {
            "node": BUDGET,
            "phase": PHASE,
            "elapsed": round(elapsed),
            #: What was left when the decision was taken, before the extension.
            "remaining": round(limit - elapsed),
            "extended_to": new,
            "ceiling": self.ceiling_s,
            "reason": reason,
        }
        log_audit_event(self.ledger, event)
        return event

    def ensure_remaining(self, seconds: float, reason: str) -> dict[str, Any] | None:
        """`extend_to(elapsed + seconds)` when less than `seconds` is left, else `None`."""
        if self.remaining_s() >= seconds:
            return None
        return self.extend_to(self.elapsed_s() + seconds, reason)


def budget_for(ledger: RunLedger, settings: Settings | None = None) -> RunBudget:
    """The run's `RunBudget`: the one registered for `ledger["run_id"]` on this same ledger, else a
    fresh unbound one (registered when the ledger has a run id). `settings` is used only for a fresh
    one; without it the defaults (`Settings()`)."""
    run_id = ledger.get("run_id")
    key = None if run_id is None else str(run_id)
    if key is not None:
        known = _REGISTRY.get(key)
        if known is not None and known.ledger is ledger:
            return known
    fresh = RunBudget(
        settings if settings is not None else Settings(lorekeeper_python=Path()), ledger
    )
    if key is not None:
        _REGISTRY[key] = fresh
    return fresh
