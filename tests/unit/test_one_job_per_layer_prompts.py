"""One job per layer — the two prompts carry the layer contract.

The same implementation detail can be written up to four times per story — the Architect's design
note, the story, the Developer's task steps, and a deviation — and the copies drift. The prompt is
the only instrument that changes what a role writes, so the contract is pinned here phrase by phrase:

- `architect_design.md`: a story `description` is "the contract: files, exported signatures, error
  codes, behaviour; no code bodies"; nothing allows a Mermaid diagram in a `description` (the Overview
  keeps its diagram); a story that cites a note does not repeat it; a note holds what several stories
  share and never one story's implementation.
- `developer.md`: a task is its title and its ids: write no steps (one rule per
  field). The budget table keeps its `steps` row as the loader's measurement of recorded plans.
- The shipped example `guidance/specs/tasks.md` shows tasks without steps, and the steering file names
  the contract.
"""

from __future__ import annotations

from autonomous_agent.grounding.guidance import example_text, steering_text
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_guidance import _parsed_task_plan


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def test_architect_prompt_states_the_story_contract() -> None:
    """The `description` row names the contract; no sentence allows a diagram in a `description`;
    the note rules are stated."""
    prompt = _collapsed(load_prompt("architect_design"))

    # The description row: the contract, no code bodies — the budget itself is unchanged.
    assert (
        "| `description` | 1,200 | the contract: files, exported signatures, error codes, "
        "behaviour; no code bodies |" in prompt
    )
    assert "no code bodies, no pseudo-code, no flowcharts" in prompt

    # The budgets stay measured; two caps are schema, quoted as literals.
    assert "measured after the run and reported, never enforced" in prompt
    assert "2,400 characters" in prompt
    assert "a task that carries steps" in prompt
    assert "more than three steps" not in prompt, "the competing rule of AA-441 is gone"
    assert "output validator" in prompt

    # No sentence allows a diagram in a description; the Overview keeps its diagram.
    assert "may have one" not in prompt
    assert "in a story's `description` for that story's sequence" not in prompt
    assert "a Mermaid diagram belongs here" in prompt
    diagram_section = prompt.split("## Include a diagram", 1)[1].split(" ## ", 1)[0]
    assert "Overview" in diagram_section
    assert "`description`" in diagram_section, "the section must say a description carries none"

    # The note rules.
    assert "A story that cites a note does not repeat it." in prompt
    assert "never one story's implementation" in prompt
    for shared in ("constants", "naming", "an error-code table", "a cross-story sequence"):
        assert shared in prompt, shared

    # The implementation-level section stays contract-level and does not read as pseudo-code.
    assert "where validation happens" not in prompt


def test_developer_prompt_asks_for_the_checklist_only() -> None:
    """A task is its title and its ids: write no steps — the one rule for `steps`, with no "at
    most three"; the `steps` budget row stays as the loader's measurement; the id rules stay."""
    prompt = _collapsed(load_prompt("developer"))
    assert "A task is its title and its ids: write no steps." in prompt
    assert "at most three" not in prompt, "one rule per field: the AA-441 cap is gone"
    assert "steps say what you changed" not in prompt
    assert "| `steps` | 160 |" in prompt
    assert "left empty on new output" in prompt
    assert "measured after the run and reported, never enforced" in prompt
    assert "a task that carries steps is refused by the output validator" in prompt
    assert "more than three steps" not in prompt
    assert "Every task references the specific requirement(s) it discharges." in prompt
    assert "`requirement_ids`" in prompt and "`story_ids`" in prompt


def test_shipped_example_and_steering_follow_the_contract() -> None:
    """`specs/tasks.md` shows tasks without steps; the steering file names the contract."""
    plan = _parsed_task_plan(example_text("developer"))
    assert len(plan.tasks) >= 4
    with_steps = {task.id: len(task.steps) for task in plan.tasks if task.steps}
    assert with_steps == {}, f"tasks showing steps: {with_steps}"
    assert all(task.requirement_ids for task in plan.tasks), "the ids are the record"

    steering = _collapsed(steering_text("architect_design"))
    assert "no code bodies" in steering
    assert "exported signatures" in steering
