"""The gate layer of the mandatory blast-radius step: record it, and report the one gap code can see.

The Solutions-Architect and the Developer each owe an impact analysis of every change they make to
existing code: which components change, that each was traced upstream in Lorekeeper, and
where each dependent the change would break is repaired. The step is built on the guidance precedent
(`grounding/guidance.py`, whose module docstring names the three layers) and splits the same way:

1. **The prompt** carries the instruction and names the tools — `## Blast radius — a mandatory step` in
   `architect_design.md` and `developer.md`.
2. **The schema** makes the record mandatory: `contracts.BlastRadius` is a required field of `Design`
   and of `TaskPlan`, a `changed` id absent from `traced` refuses the artifact, and so does an
   `Impact.repaired_by` naming no story or task of the same artifact.
3. **The gate** — this module — writes the record to `trace.jsonl` through `record_blast_radius`, so
   the analysis survives the run as a fact the run report and a human can read, and reports the one
   gap that spans two artifacts (`unrepaired_design_impacts`).

**Halt versus report.** A dangling id *inside* one artifact is refused by the schema, because it is the
same shape as a story citing an unknown requirement. A gap *between* artifacts — an impact the
architect recorded that the plan neither names nor repairs through the story the architect assigned —
is provenance, and is **reported, never a halt**: refusing it would spend a paid Developer run over a
citation style, the failure mode `contracts.resolve_requirement_id` exists to avoid. Traceability halts;
this reports. And, as everywhere in this pipeline, a repair is **recorded, never verified**.

**The trace event** is `{"node": "blast_radius", "phase": "exit", "role", "artifact", "changed",
"traced", "impacts", "summary", "findings"}`, checked against the three consumers `docs/architecture.md`
names for a new kind: `nodes/terminal.py::_joins` filters `phase == "exit"` and then dispatches on the
three gate node names, so a `blast_radius` node falls through every arm and adds nothing to the
traceability matrix; the provenance table keeps `node == "guidance"`; and `activity.recount_events`
counts only `node in {"model", "tool"}`, so no activity counter moves.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from autonomous_agent.contracts import BlastRadius, TaskPlan, id_covered
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE
from autonomous_agent.ledger import RunLedger, append_trace

#: The trace `node` of the one event each gate writes for its role's record.
BLAST_RADIUS_NODE = "blast_radius"

#: The `phase` of the one event that carries a role's record. The gates write further events under
#: the same node (the consumers looked up, the reach of the pages); those carry no record.
BLAST_RADIUS_RECORD_PHASE = "exit"

#: The three lists of a record a reader counts.
BLAST_RADIUS_LISTS = ("changed", "traced", "impacts")

#: Where `design_gate` stashes the architect's impacts (each an `Impact.model_dump()`) for `task_gate`
#: to compare the plan against. In the ledger rather than re-read from `design.json`, for the reason
#: `req_gate.REQUIREMENTS_KEY` gives: the ledger is what `resume` restores, and a stash a later gate
#: reads is a fact about the run rather than a second parse of an artifact.
DESIGN_IMPACTS_KEY = "design_impacts"

#: The finding for a role whose artifact carried no record at all - unreachable for an artifact that
#: validated, since the field is required, and written for the same reason `guidance_findings` reports
#: a `None` record: an absence must be a fact in the trace rather than a blank nobody notices.
UNRECORDED = "no blast radius was recorded for this artifact"


def record_blast_radius(
    ledger: RunLedger,
    role: str,
    record: BlastRadius | None,
    findings: Iterable[str] = (),
) -> list[str]:
    """Write one role's blast-radius record to the trace, and return the findings recorded with it.

    Called by the deterministic gate that reads the role's artifact, beside `record_guidance` and for
    the same reason: the gate is the first place the artifact exists as a validated object, and a record
    written by the role would be the role's own account of its own analysis.

    `findings` are the caller's - `task_gate` passes `unrepaired_design_impacts` - and a `None` record
    adds `UNRECORDED` to them. Never raises on its inputs: an unknown role records an empty artifact
    name rather than a `KeyError`, and a `None` record writes empty lists. An I/O failure of the trace
    log propagates exactly as `record_guidance`'s does, because the gate's own exit event two lines
    later would fail the same way, and a record must never be silently missing from the log.
    """
    recorded = list(findings)
    if record is None:
        recorded.append(UNRECORDED)
    guidance = ROLE_GUIDANCE.get(role)
    append_trace(
        ledger,
        {
            "node": BLAST_RADIUS_NODE,
            "phase": BLAST_RADIUS_RECORD_PHASE,
            "role": role,
            "artifact": guidance.artifact if guidance is not None else "",
            "changed": list(record.changed) if record else [],
            "traced": list(record.traced) if record else [],
            "impacts": [impact.model_dump() for impact in record.impacts] if record else [],
            "summary": record.summary if record else "",
            "findings": recorded,
        },
    )
    return recorded


def blast_radius_counts(record: Any) -> dict[str, int] | None:
    """The lengths of the three lists of a record, or `None` for something that is not a record.

    `record` is a `blast_radius` trace event of the record phase or the `blast_radius` object of a
    `design.json` / `tasks.json`. A mapping naming none of the three lists is not a record, so an
    event of another phase under the same node yields `None` rather than three zeros. A list that
    is absent or of another type counts 0. Never raises.
    """
    if not isinstance(record, Mapping) or not any(name in record for name in BLAST_RADIUS_LISTS):
        return None
    return {
        name: len(value) if isinstance(value := record.get(name), list) else 0
        for name in BLAST_RADIUS_LISTS
    }


def stashed_design_impacts(ledger: RunLedger) -> list[dict[str, Any]]:
    """The impacts `design_gate` stashed, or `[]` - and **never raises**, like
    `req_gate.stashed_requirements` and for its reason: a run resumed from a `ledger.json` written before
    this key existed, a ledger that is not a mapping, or a value of some other shape are all "nothing
    to compare against", and none is worth a run that has already been paid for. Non-dict entries are
    dropped: an impact this code cannot read is not one it can report a gap against."""
    try:
        stashed = ledger[DESIGN_IMPACTS_KEY]
    except KeyError, TypeError:
        return []
    if not isinstance(stashed, list):
        return []
    return [item for item in stashed if isinstance(item, dict)]


def unrepaired_design_impacts(design_impacts: list[dict[str, Any]], plan: TaskPlan) -> list[str]:
    """One finding per architect's impact the plan carries neither way - **reported, never a halt**.

    A design impact is carried when the plan's own record has an impact on the same component
    (`id_covered`, so an `#arity` suffix present on one side only still matches - the same leniency the
    schema applies between `changed` and `traced`), **or** when some task cites the story the architect
    assigned the repair to in its `story_ids`. Either is the Developer saying "I saw this and here is
    where it is handled"; the gap worth a human's eye is the impact that appears in neither place.

    Never raises: entries are dicts from `Impact.model_dump()` on a live run, but a resumed ledger can
    hold anything, so a component that is missing or blank is skipped rather than reported against an
    empty string. Nothing here verifies that a repair works - see the module docstring.
    """
    plan_components = [impact.component for impact in plan.blast_radius.impacts]
    cited_stories = {
        story_id.strip() for task in plan.tasks for story_id in task.story_ids if story_id.strip()
    }
    findings: list[str] = []
    for impact in design_impacts:
        component = str(impact.get("component") or "").strip()
        if not component:
            continue
        if id_covered(component, plan_components):
            continue
        repaired_by = str(impact.get("repaired_by") or "").strip()
        if repaired_by and repaired_by in cited_stories:
            continue
        service = str(impact.get("service") or "").strip()
        where = f" in {service}" if service else ""
        if repaired_by:
            findings.append(
                f"the design's impact on {component!r}{where} is repaired by story {repaired_by!r}, "
                f"but the plan records no impact on that component and no task cites "
                f"{repaired_by!r} in story_ids"
            )
        else:
            findings.append(
                f"the design's impact on {component!r}{where} names no repairing story, and the "
                f"plan records no impact on that component"
            )
    return findings
