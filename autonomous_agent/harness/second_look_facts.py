"""What the records say of the second look at a finished design.

Small readers `flow_facts` calls:

- `mark_reach_turns` - which of the design role's own model calls were the second look's
  (`architect_design`/`reach_reask`): the calls that ended inside the look's call window. They
  are the phase `reach_reask` of `x.profile.design`.
- `issue_facts` - the scope evidence ask's issues by surface with their kind and verdict, and
  the verdicts counted.
- `reach_extras` - the second look's whole `error` text, the further keys of its event,
  the asked parts the design's summary had dismissed, and what the design gate's
  consumers event says of the role's lookup record (`gate_lookup`).

Every reader is total: a shape it does not know reads `not_applicable` with the reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

Json = dict[str, Any]

#: The phase of `x.profile.design` that holds the second look's calls.
DESIGN_REACH_REASK = "reach_reask"
#: Seconds of slack around the look's call window (`at - call_s .. at`): stamps are rounded.
REACH_CALL_SLACK_S = 2.0
#: The keys of the `reach_reask` event the dump copies as they are.
REACH_EVENT_KEYS: tuple[str, ...] = (
    "bound",
    "cut_parts",
    "dismissed_asked",
    "all_dismissed",
    "names_index",
    "model_calls",
    "truncated_here",
    "lists_cut",
    "space_filtered",
    "workspace_read",
    "introduced",
    "truncated_design",
    "lookup_record",
)
NO_ISSUE_KINDS = "recorded before the scope ask's issues carried a kind"
NO_VERDICTS = (
    "no issue of this ask carries a verdict: recorded before AA-858, or no decision asked about "
    "cited a component the lookup judged"
)
NO_ROLE_LOOKUP = "recorded before AA-888: the design gate looked the consumers up for itself"


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def mark_reach_turns(turns: Sequence[Json], event: Mapping[str, Any], stamp_key: str = "at") -> int:
    """Mark (`turn["reach"] = True`) the role's own calls that are the second look's: walking
    back from the last, every call that ended inside the look's call window and that no scope
    event has claimed. Returns how many. An event that asked nothing, or one without a stamp or
    a call time (the call never reached the model), marks none.

    An event that counts its calls (`model_calls`) marks that many, walking
    back from the last unclaimed call - no stamp of the event or of a call is read, so a call
    event without one, or a failed look that was never stamped, is still the look's."""
    if event.get("asked") is not True:
        return 0
    at, call_s = _number(event.get(stamp_key)), _number(event.get("call_s"))
    count = event.get("model_calls")
    marked = 0
    if isinstance(count, int) and not isinstance(count, bool):
        for turn in reversed(turns):
            if marked >= count or "scope" in turn or turn.get("reach"):
                break
            turn["reach"] = True
            if at is not None and call_s is not None:
                turn["reach_start"] = at - call_s
            marked += 1
        return marked
    if at is None or call_s is None:
        return 0
    for turn in reversed(turns):
        ended = _number((turn.get("call") or {}).get(stamp_key))
        if ended is None or "scope" in turn or turn.get("reach"):
            break
        if not at - call_s - REACH_CALL_SLACK_S <= ended <= at + REACH_CALL_SLACK_S:
            break
        turn["reach"] = True
        # The look began here, after the detail segments: its span is not theirs.
        turn["reach_start"] = at - call_s
        marked += 1
    return marked


def issue_facts(event: Mapping[str, Any]) -> Json:
    """`issue_kinds` - per issue of a scope ask its `surface`, `kind` and `verdict` (`None` where
    the lookup judged nothing) - and `verdicts`, the count per verdict."""
    issues = [i for i in event.get("issues") or [] if isinstance(i, Mapping)]
    if any("kind" not in i for i in issues):
        return {
            "issue_kinds": {"not_applicable": NO_ISSUE_KINDS},
            "verdicts": {"not_applicable": NO_ISSUE_KINDS},
        }
    rows = [
        {"surface": i.get("surface"), "kind": i.get("kind"), "verdict": i.get("verdict")}
        for i in issues
    ]
    counted = Counter(str(r["verdict"]) for r in rows if r["verdict"])
    return {
        "issue_kinds": rows,
        "verdicts": dict(counted) if counted or not rows else {"not_applicable": NO_VERDICTS},
    }


def reach_extras(event: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> Json:
    """What the dump adds to the second look's block (module docstring)."""
    facts: Json = {key: event[key] for key in REACH_EVENT_KEYS if key in event}
    facts["dismissed"] = [
        str(i.get("part"))
        for i in event.get("issues") or []
        if isinstance(i, Mapping) and i.get("dismissed")
    ]
    if "error" in event:
        # Whole: the reason a paid ask failed is read from here.
        facts["error"] = " ".join(str(event["error"]).split())
    gate = next(
        (
            e
            for e in reversed(events)
            if e.get("node") == "blast_radius" and e.get("phase") == "consumers"
        ),
        None,
    )
    looked = (gate or {}).get("role_lookup")
    facts["gate_lookup"] = (
        dict(looked) if isinstance(looked, Mapping) else {"not_applicable": NO_ROLE_LOOKUP}
    )
    return facts
