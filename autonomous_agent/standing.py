"""Gate findings left standing.

The gates record findings and refuse nothing for them: `task_gate`'s `p0_tasks` and
`overview_oversize`, `design_gate`'s `verbosity`, the fan-out's path claimed by two stories. None is
re-asked - the task gate runs after the children built, and a length is a quality signal - so each is
noted here, under `ledger["standing_findings"]`, and `status.md` lists them in one section
(`flow_facts` reads the same facts from the trace as `x.findings`).

Total over its inputs: a ledger of another shape is replaced, `None` is ignored, nothing raises.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The ledger key: a list of `{"node", "kind", "text"}` in the order the gates noted them.
STANDING_KEY = "standing_findings"
#: The fan-out's finding kind: one path in two stories' merged implementation lists.
PATH_CLAIMED_TWICE = "path_claimed_twice"


def note_standing(ledger: Any, node: str, kind: str, text: str) -> None:
    """Append one finding left standing, once. Never raises; a ledger that is not a mapping is ignored."""
    if not isinstance(ledger, dict):
        return
    try:
        previous = ledger.get(STANDING_KEY)
        stashed = [f for f in previous if isinstance(f, dict)] if isinstance(previous, list) else []
        entry = {"node": str(node), "kind": str(kind), "text": " ".join(str(text).split())}
        if entry not in stashed:
            stashed.append(entry)
        ledger[STANDING_KEY] = stashed
    except Exception:  # noqa: BLE001, S110 - a record, never the gate's outcome
        pass


def standing_findings(ledger: Any) -> list[dict[str, str]]:
    """The findings noted so far, well-formed entries only; `[]` on any other shape."""
    stashed = ledger.get(STANDING_KEY) if isinstance(ledger, Mapping) else None
    return [
        {"node": str(f["node"]), "kind": str(f["kind"]), "text": str(f.get("text", ""))}
        for f in (stashed if isinstance(stashed, list) else [])
        if isinstance(f, Mapping) and "node" in f and "kind" in f
    ]
