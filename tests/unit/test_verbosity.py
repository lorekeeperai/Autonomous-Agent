"""`autonomous_agent/verbosity.py`: per-field soft budgets, measured in code and never refused.

Four tests, one per property the module has to have: a finding names the field *and* its path, a terse
artifact of the recorded shape yields none, a partial artifact yields findings rather than an exception,
and the real artifacts on disk are over budget — which is what makes the numbers a measurement
rather than an aspiration nothing has ever exceeded.

The fixtures are imported from the suites that already own the shapes (`test_render.py` for the
requirement and the story, `test_design_gate.py` / `test_task_gate.py` for the artifacts that wrap
them) so this file cannot drift on what a real artifact looks like. The corpus read goes through
`tests.harness.recorded_runs.sweep_designs()`, the only test code allowed to touch
the runs directory: it skips by itself when the checkout holds no run directory, so there is no
`pytest.skip` here, and the figures go through `measure` rather than being asserted.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.contracts import Design, RequirementSet, UserStory
from autonomous_agent.verbosity import FIELD_BUDGETS, VerbosityFinding, verbosity_findings
from tests.harness.recorded_runs import DesignRecord, measure, sweep, sweep_designs
from tests.unit.test_design_gate import design
from tests.unit.test_render import _requirement, _requirement_set, _story
from tests.unit.test_task_gate import plan, task

REQUIREMENT_BUDGETS = FIELD_BUDGETS[RequirementSet.__name__]
STORY_BUDGETS = FIELD_BUDGETS[Design.__name__]


def test_findings_name_the_over_budget_field_and_its_path() -> None:
    """One over-long acceptance criterion, found with its index, its length and its budget."""
    budget = REQUIREMENT_BUDGETS["acceptance_criteria"]
    verbose = "WHEN a campaign is requested THE Service SHALL return a count, " * 20
    artifact = _requirement_set(
        _requirement(
            "R3",
            "THE Service SHALL report reach per campaign",
            acceptance_criteria=["WHEN asked THE Service SHALL answer", verbose],
        )
    )
    assert verbosity_findings(artifact) == [
        VerbosityFinding("requirements[R3].acceptance_criteria[1]", len(verbose), budget)
    ]


def test_a_terse_artifact_has_no_findings() -> None:
    """The recorded-shape fixtures, every field inside its budget: nothing to report, in all three."""
    assert (
        verbosity_findings(_requirement_set(_requirement("R1", "THE Service SHALL report"))) == []
    )
    assert verbosity_findings(design(_story("S1", "Reach endpoint"))) == []
    assert verbosity_findings(plan(task("T1"))) == []


def test_findings_never_raise_on_a_partial_artifact() -> None:
    """An empty story list, a missing field, a `None` inside a list and a non-string value.

    `model_construct` rather than the constructor: `Design` refuses an empty `stories` and a story
    whose `description` is an int, and the point of the test is the walker's behaviour on an artifact
    the schema would not have accepted — the module is asked to measure, never to validate.
    """
    assert verbosity_findings(Design.model_construct(stories=[])) == []
    assert verbosity_findings(Design.model_construct()) == []

    partial = Design.model_construct(
        stories=[
            UserStory.model_construct(
                id="S1", title=None, description=17, test_plan=["ok", None, "z" * 500]
            ),
            UserStory.model_construct(id="S2", description="x" * 5_000, test_plan=None),
        ]
    )
    findings = verbosity_findings(partial)
    assert [finding.path for finding in findings] == [
        "stories[S1].test_plan[2]",
        "stories[S2].description",
    ]
    assert findings[1] == VerbosityFinding(
        "stories[S2].description", 5_000, STORY_BUDGETS["description"]
    )


#: What the sweep supplies for a design recorded without the required `blast_radius`,
#: on `test_dev_pool.py`'s precedent: only when the key is absent, so a recorded artifact that carries
#: the field is validated as written.
_RECORDED_BEFORE_BLAST_RADIUS = {
    "summary": "recorded before blast_radius existed (19/09/2026); supplied by the sweep, not the role"
}


def _validated_designs(records: list[DesignRecord]) -> list[tuple[str, Design]]:
    """Every swept `design.json` as `(run name, Design)`; an unparseable one is a finding, not a filter."""
    out: list[tuple[str, Design]] = []
    for record in records:
        assert record.error == "", f"{record.path}: {record.error}"
        data: dict[str, Any] = json.loads(record.path.read_text(encoding="utf-8"))
        if "blast_radius" not in data:
            data = {**data, "blast_radius": _RECORDED_BEFORE_BLAST_RADIUS}
        try:
            out.append((record.aa_run_id, Design.model_validate(data)))
        except ValidationError as exc:
            pytest.fail(f"{record.path} no longer parses as a Design: {exc}")
    return out


@sweep("designs")
def test_the_recorded_runs_are_over_budget() -> None:
    """The budgets are the measurement, not an aspiration: the designs on disk exceed them.

    The budgets are in the hundreds of characters, so a corpus with no over-budget field would mean the
    table was written for the artifacts the roles *should* emit and measures nothing about the ones they do.
    The figures are measured (`note:` line, terminal summary) rather than asserted: the corpus grows
    with every paid trial and shrinks when run directories are archived.
    """
    designs = _validated_designs(sweep_designs())
    findings = [(name, verbosity_findings(artifact)) for name, artifact in designs]
    over = [name for name, found in findings if found]
    worst = max((f.chars for _, found in findings for f in found), default=0)
    measure(
        "verbosity",
        designs=len(designs),
        designs_over_budget=len(over),
        findings=sum(len(found) for _, found in findings),
        worst_field_chars=worst,
    )

    # Non-vacuity, as truthiness: the sweep skipped by itself if there was no run directory at all.
    assert designs, "no design.json under any run directory on this checkout"
    assert over, "no recorded design has an over-budget field: the budgets measure nothing"
