"""Per-field soft budgets for the three artifacts: measured in code, reported, never refused.

One pure function — `verbosity_findings(artifact)` — over a `RequirementSet`, a `Design` or a
`TaskPlan`, returning a `VerbosityFinding(path, chars, budget)` for every string longer than its
field's budget, in document order. No ledger, no trace, no I/O, no mutation, and **no raise on any
input**: a missing field, a `None` inside a list and a value that is not a string are skipped, because
this module measures an artifact and never validates one.

**Why a budget and not a `max_length`.** The artifacts grow large when the roles write for a human
reader, and a large artifact is one model response the provider may not finish. The
instrument that changes what a role writes is its **prompt**; a schema constraint would only refuse the
artifact after it was paid for, and would refuse every artifact already on disk. So the budget is the
*measurement* that makes the prompt's effect visible run over run, on the same posture as
`req_gate.note_overview_oversize` and `contracts.evidence_findings`: a finding, never a refusal.

**The numbers are the terse size, not the measured one** — one EARS sentence, one line per test-plan
item or task step, an id per `existing_surfaces` entry — deliberately small. They are `int` constants rather than
settings: nothing branches on them, so an operator switch would only let a run silence its own
measurement.

**What is not budgeted.** `markdown` — the roles' Overview — has its own finding already
(`OVERVIEW_SOFT_LIMIT_CHARS`, one `overview_oversize` event per gate), and a second report of the same
field in the same run would be one fact counted twice. Ids, paths, service and API names, and the
`guidance` record are not prose a role can pad: `writes_under` entries are eight segments deep on disk
and `evidence` is a component id `evidence_findings` already reports on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autonomous_agent.contracts import Design, RequirementSet, TaskPlan

#: The trace phase a gate records for these findings (nothing here writes it).
VERBOSITY = "verbosity"

#: Field -> character budget, one table per artifact, keyed by the artifact model's own name so the
#: table a reader wants is the one the artifact is called. The fields are the items' — a requirement's,
#: a story's, a task's — because that is where the measured weight is; see the module docstring for
#: what is deliberately absent. Insertion order is the order a finding list reports a single item's
#: fields in.
FIELD_BUDGETS: Mapping[str, Mapping[str, int]] = {
    RequirementSet.__name__: {
        # One EARS sentence each: "WHEN <trigger> THE <entity> SHALL <response>".
        "statement": 200,
        "input": 100,
        "logic": 280,
        "measurable_output": 120,
        "acceptance_criteria": 200,
        # A Lorekeeper component or route id, not a sentence about one.
        "existing_surfaces": 120,
        "assumption": 300,
    },
    Design.__name__: {
        "title": 120,
        # Imperative instruction — files, signatures, paths, error cases — not an explanation.
        "description": 1_200,
        "test_plan": 160,
        "measurable_done": 200,
    },
    TaskPlan.__name__: {
        "title": 120,
        # One action per step.
        "steps": 160,
    },
}

#: Artifact model name -> the field holding its item list. The path a finding names starts here.
_ITEM_FIELD: Mapping[str, str] = {
    RequirementSet.__name__: "requirements",
    Design.__name__: "stories",
    TaskPlan.__name__: "tasks",
}


@dataclass(frozen=True)
class VerbosityFinding:
    """One field over its budget: where it is, how long it is, and what the budget was.

    `path` is the field's position in the artifact — `requirements[R3].acceptance_criteria[2]`,
    `stories[S4].test_plan[1]`, `tasks[T12].steps[0]` — with the item's own id in the brackets so a
    reader can find it in the rendered document, falling back to the item's index when it has none.
    """

    path: str
    chars: int
    budget: int

    def __str__(self) -> str:
        return f"{self.path}: {self.chars} chars (budget {self.budget})"


def verbosity_findings(artifact: RequirementSet | Design | TaskPlan) -> list[VerbosityFinding]:
    """Every over-budget field of `artifact`, in document order; `[]` is "measured, none over".

    Item order first, then the artifact's table order, then list index. Returns `[]` rather than
    raising for anything it cannot read: an artifact whose name has no table, an item list that is not
    a list, an absent field, a `None` or a non-string value.
    """
    name = type(artifact).__name__
    budgets = FIELD_BUDGETS.get(name)
    item_field = _ITEM_FIELD.get(name)
    if budgets is None or item_field is None:
        return []
    items = getattr(artifact, item_field, None)
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    findings: list[VerbosityFinding] = []
    for index, item in enumerate(items):
        prefix = f"{item_field}[{_item_id(item, index)}]"
        for field, budget in budgets.items():
            findings.extend(
                _field_findings(getattr(item, field, None), f"{prefix}.{field}", budget)
            )
    return findings


def _item_id(item: Any, index: int) -> str:
    """The item's `id` when it has a non-empty string one, else its position in the list."""
    ident = getattr(item, "id", None)
    return ident if isinstance(ident, str) and ident else str(index)


def _field_findings(value: Any, path: str, budget: int) -> list[VerbosityFinding]:
    """The findings for one field: at most one for a string, one per over-budget entry for a list."""
    if isinstance(value, str):
        return [VerbosityFinding(path, len(value), budget)] if len(value) > budget else []
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return [
            VerbosityFinding(f"{path}[{i}]", len(entry), budget)
            for i, entry in enumerate(value)
            if isinstance(entry, str) and len(entry) > budget
        ]
    return []
