"""End-to-end test of concise stories and tasks.

One test, five numbered assertion groups:

1. `TaskDetails`'s tool schema has no `steps` and a task sent with one step is refused naming `steps`;
   a recorded plan with 14-step tasks loads and renders (the loaders are uncapped);
2. `developer.md` carries the checklist-only rule and not "at most three";
3. `segment_prompt` of a design segment carries the contract rule and of a plan segment the no-steps
   rule (`DESIGN_SEGMENT_RULE` / `PLAN_SEGMENT_RULE`);
4. the scripted over-cap `StoryDetails` answer completes in one segment with two model calls and no
   `retried`/`failed` event (`tests/unit/test_segment_description_cap.py`, run here as group 4);
5. `.sdd/DESIGN.md` holds the two Decisions the cap rests on.

Group 1's corpus read is a sweep (`recorded_runs.sweep_plans`): every recorded `tasks.json` that parses
loads through `TaskPlan` and renders through `render_tasks`, whatever its step counts; the longest task
is measured, not asserted, and the one count asserted is non-vacuity — a plan on disk whose tasks carry
steps, the shape `STEPS_MAX_ITEMS` 0 must keep loading. The 14-step task is also built synthetically, so
the group holds on a box without the corpus.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.authoring import STEPS_MAX_ITEMS, AuthoredTask
from autonomous_agent.contracts import Task, TaskPlan
from autonomous_agent.nodes.render import render_tasks
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENT_RULE,
    PLAN_SEGMENT_RULE,
    TaskDetails,
    segment_prompt,
)
from autonomous_agent.roles.factory import load_prompt
from tests.harness.recorded_runs import measure, sweep, sweep_plans
from tests.unit.test_dev_pool import _recorded_before_blast_radius, _recorded_before_unfinished
from tests.unit.test_segment_description_cap import (
    test_an_over_cap_description_is_asked_again_in_a_conversation_of_its_own,
)
from tests.unit.test_segments import (
    design_sketch,
    plan_sketch,
    skeleton,
    task_skeleton,
)
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")
#: The rule `developer.md` states for `steps`, the one rule for the field.
CHECKLIST_RULE = "A task is its title and its ids: write no steps."
#: The sentence the two Decisions are recognised by.
DECISION_STAMP = "| 04/11/2026 19:02 |"
FOURTEEN_STEPS = [f"step {n}: edit `file_{n}.py`" for n in range(1, 15)]


def _task(tid: str, steps: list[str]) -> dict[str, Any]:
    return {
        "id": tid,
        "title": f"do {tid}",
        "requirement_ids": ["R-1"],
        "story_ids": ["S-1"],
        "steps": steps,
    }


def _plan(*tasks: dict[str, Any]) -> TaskPlan:
    return TaskPlan(
        markdown="Tasks, in order.",
        tasks=[Task.model_validate(t) for t in tasks],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _one_error(exc: ValidationError) -> dict[str, Any]:
    errors = exc.errors()
    assert len(errors) == 1, errors
    return errors[0]


#: The first minute from which a recorded plan carries no `steps` (`STEPS_MAX_ITEMS = 0`), so the floor
#: `with_steps > 0` is a statement about plans recorded **before** it. Compared as `YYYYMMDDHHMM`.
PRE_CAP_CUTOFF = "202611050000"

#: `DDMMYYYYTHHMM` as the harness stamps run ids, bounded by non-digits so an AgentCore invocation id
#: (`aa-20261106T110751-…`, `YYYYMMDDTHHMMSS`) is not read as one.
_RUN_ID_STAMP = re.compile(r"(?<!\d)(?P<d>\d{2})(?P<m>\d{2})(?P<y>\d{4})T(?P<hm>\d{4})(?!\d)")


def _recorded_before_cap(run_id: str) -> bool:
    """Whether a run id's `DDMMYYYYTHHMM` stamp predates `PRE_CAP_CUTOFF`; an id without such a stamp
    (an AgentCore invocation id, a hand-made directory) is never a pre-cap plan."""
    found = _RUN_ID_STAMP.search(run_id)
    if found is None or not (1 <= int(found["m"]) <= 12 and 1 <= int(found["d"]) <= 31):
        return False
    stamp = f"{found['y']}{found['m']}{found['d']}{found['hm']}"
    return stamp < PRE_CAP_CUTOFF


@sweep("plans")
def test_recorded_plans_with_steps_still_load_and_render() -> None:
    """Every recorded `tasks.json` that parses loads through the uncapped `TaskPlan` and renders; the
    longest task on disk is measured and reported, never asserted. The floor `with_steps > 0` holds
    over the plans recorded before `PRE_CAP_CUTOFF` and is vacuous, note printed, when the corpus
    holds none."""
    longest = 0
    with_steps = 0
    pre_cap = 0
    for record in sweep_plans():
        if record.errors or record.payload is None:
            continue
        pre_cap += _recorded_before_cap(record.run_id)
        plan = TaskPlan.model_validate(
            _recorded_before_unfinished(_recorded_before_blast_radius(dict(record.payload)))
        )
        rendered = render_tasks(plan)
        assert "## Tasks" in rendered, record.path
        steps = max((len(task.steps) for task in plan.tasks), default=0)
        longest = max(longest, steps)
        with_steps += steps > STEPS_MAX_ITEMS
    note = measure(
        "plans_with_steps", with_steps=with_steps, longest_task_steps=longest, pre_cap_plans=pre_cap
    )
    # The floor is a statement about pre-cap plans; over a corpus that holds none it is
    # vacuous — measured and printed, not asserted (a sweep's only skip is the empty corpus).
    if pre_cap:
        assert with_steps > 0, note


async def test_exit_criteria_concise_stories_and_tasks(tmp_path: Path) -> None:
    # --- 1. The output schema has no `steps`; one step is refused naming it; recorded plans load ------
    assert STEPS_MAX_ITEMS == 0
    schema = TaskDetails.model_json_schema()
    assert "steps" not in schema["$defs"]["AuthoredTask"]["properties"], "criterion 1: not shown"
    assert "steps" not in str(schema["$defs"]["AuthoredTask"].get("required", []))
    assert "steps" in Task.model_json_schema()["properties"], "the loader keeps the field"
    TaskDetails(tasks=[_task("T-1", [])])
    assert (
        TaskDetails(tasks=[{k: v for k, v in _task("T-1", []).items() if k != "steps"}])
        .tasks[0]
        .steps
        == []
    ), "an omitted field reads as no steps"
    with pytest.raises(ValidationError) as refusal:
        TaskDetails(tasks=[_task("T-1", ["one step"])])
    error = _one_error(refusal.value)
    assert error["loc"] == ("tasks", 0, "steps"), "criterion 1: the error names the field"
    assert str(STEPS_MAX_ITEMS) in error["msg"]
    assert AuthoredTask.model_fields["steps"].default_factory is list
    fourteen = _plan(_task("T-1", FOURTEEN_STEPS), _task("T-2", []))
    assert [len(t.steps) for t in fourteen.tasks] == [14, 0], "the loader is uncapped"
    rendered = render_tasks(fourteen)
    assert "T-1" in rendered and "T-2" in rendered and FOURTEEN_STEPS[13] in rendered
    assert "- [ ] T-2. do T-2" in rendered, "a task without steps renders as its one line"
    test_recorded_plans_with_steps_still_load_and_render()

    # --- 2. The Developer prompt: the checklist-only rule, and no competing cap ----------------------
    developer = " ".join(load_prompt("developer").split())
    assert CHECKLIST_RULE in developer, "criterion 2"
    assert "at most three" not in developer, "criterion 2: one rule for `steps`"
    assert "left empty on new output" in developer, "the budget table keeps the loader's row"
    assert "refused by the output validator" in developer

    # --- 3. Each detail call is briefed with its layer's rule -----------------------------------------
    design_prompt = segment_prompt(design_sketch("S1", "S2"), [skeleton("S1")], [], number=1, of=2)
    assert DESIGN_SEGMENT_RULE in design_prompt and PLAN_SEGMENT_RULE not in design_prompt
    for phrase in ("no code bodies, no pseudo-code, no flowcharts", "design/notes/", "2,400"):
        assert phrase in DESIGN_SEGMENT_RULE, phrase
    plan_prompt = segment_prompt(
        plan_sketch(task_skeleton("1", "S-1"), task_skeleton("2", "S-2")),
        [task_skeleton("1", "S-1")],
        [],
        number=1,
        of=2,
    )
    assert PLAN_SEGMENT_RULE in plan_prompt and DESIGN_SEGMENT_RULE not in plan_prompt
    assert "write no steps" in PLAN_SEGMENT_RULE
    assert "writes steps" not in plan_prompt, "criterion 3: no sentence asks the batch for steps"

    # --- 4. The over-cap answer: one segment, two model calls, no engine re-ask --------------------
    await test_an_over_cap_description_is_asked_again_in_a_conversation_of_its_own(tmp_path / "cap")

    # --- 5. The two Decisions, and the rule in the documents -------------------------------------------
    design_doc = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    rows = [line for line in design_doc.splitlines() if line.startswith(DECISION_STAMP)]
    option_a = [r for r in rows if "option A, the minimal task record" in r]
    superseded = [r for r in rows if "superseded a second time" in r]
    assert len(option_a) == 1 and len(superseded) == 1, "criterion 5: two Decisions"
    assert "`AuthoredTask` drops `steps` from the output schema" in option_a[0]
    assert "`SkipJsonSchema`" in option_a[0] and "`max_length=0`" in option_a[0]
    assert "No code reads `steps`" in option_a[0], "the evidence"
    assert "*Agent-optimised artifacts and segmented authoring*" in superseded[0]
    assert "`Task.steps`" in superseded[0] and "`UserStory.description` past 2,400" in superseded[0]
    for name in DOCS:
        if name == "docs/operator-guide.md":
            continue  # the guide does not describe the task record
        text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
        assert "re-asked in-conversation" in text, name
        assert "`steps` left the output schema" in text, name
