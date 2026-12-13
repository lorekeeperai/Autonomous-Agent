"""`autonomous_agent/authoring.py` — the caps live on the models the model is *asked for*, not on the
artifact models.

Prompt-only length rules leave stories over their budget, so a refusal
that names the field is the instrument. The refusal must land where the model can answer it —
the detail calls' output models `StoryDetails` / `TaskDetails` — and nowhere a recorded artifact is
loaded: `Design`, `TaskPlan`, `UserStory`, `Task` stay uncapped so every `design.json` / `tasks.json`
under the runs directory keeps parsing (the sweeps in `test_segments.py`, `test_render.py`,
`test_dev_pool.py`). The last test drives Strands' own `StructuredOutputTool`, because that is the
code path that turns pydantic's error into the tool-result text the model reads.

Concise stories and tasks: `AuthoredTask`
drops `steps` from the schema the model is shown (`SkipJsonSchema`) and refuses a task that writes one
anyway (`max_length=0`, `STEPS_MAX_ITEMS`); no code reads `steps`, so the task record is its title and
its ids. `contracts.Task.steps` stays optional and uncapped, so every recorded plan loads and renders.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    STEPS_MAX_ITEMS,
    AuthoredStory,
    AuthoredTask,
)
from autonomous_agent.contracts import Design, Task, TaskPlan, UserStory
from autonomous_agent.nodes.render import render_tasks
from autonomous_agent.nodes.segments import (
    StoryDetails,
    TaskDetails,
    segment_output_models,
)


def _story(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R-1"],
        "title": "Add reach endpoint",
        "description": "Expose a new read-only endpoint.",
        "test_plan": ["returns 200 for a known campaign"],
        "measurable_done": "p95 under 400ms on the fixture corpus",
    }
    base.update(kw)
    return base


def _task(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "T1",
        "title": "Add the endpoint",
        "requirement_ids": ["R-1"],
        "story_ids": ["S-1"],
    }
    base.update(kw)
    return base


def _guidance() -> dict[str, Any]:
    return {
        "queries": ["requirement templates"],
        "sources": ["standards@main::docs.requirements"],
        "fallback_used": False,
        "fallback_file": None,
        "summary": "the house template requires EARS acceptance criteria",
    }


def _blast_radius() -> dict[str, Any]:
    return {
        "changed": [],
        "traced": [],
        "impacts": [],
        "summary": "purely additive: no existing component is changed",
    }


def _one_error(exc: ValidationError) -> dict[str, Any]:
    errors = exc.errors()
    assert len(errors) == 1, errors
    return errors[0]


# --- the constants and the two authored item models ----------------------------------------------


def test_the_caps_are_twice_the_budget_and_zero_steps() -> None:
    """2,400 is twice the 1,200 `description` budget (which stays the target); zero steps is
    the `developer.md` rule (a task is its title and its ids).
    Pinned so a change to either is a deliberate edit of this test."""
    assert DESCRIPTION_MAX_CHARS == 2_400
    assert STEPS_MAX_ITEMS == 0
    assert issubclass(AuthoredStory, UserStory)
    assert issubclass(AuthoredTask, Task)


def test_story_details_refuses_a_description_past_the_cap_naming_the_field() -> None:
    """2,401 chars is refused with `loc` ending in `description` and the cap in the message; 2,400 is
    accepted. The `loc` and the `msg` are what Strands puts in front of the model."""
    StoryDetails(stories=[_story(description="x" * DESCRIPTION_MAX_CHARS)])
    with pytest.raises(ValidationError) as excinfo:
        StoryDetails(stories=[_story(description="x" * (DESCRIPTION_MAX_CHARS + 1))])
    error = _one_error(excinfo.value)
    assert error["loc"] == ("stories", 0, "description")
    assert "2,400" in error["msg"]  # beside the length sent and the overage


def test_task_details_has_no_steps_and_refuses_one() -> None:
    """The schema the model reads has no `steps` under the task item — neither in
    `model_json_schema()` nor in the tool spec Strands hands Bedrock — and a task that writes one step
    anyway is refused with `loc` ending in `steps`. An omitted or `None` `steps` loads as `[]` (the
    inherited `_absent_is_empty` validator survives `SkipJsonSchema`)."""
    task_schema = TaskDetails.model_json_schema()
    task_props = task_schema["$defs"]["AuthoredTask"]["properties"]
    assert "steps" not in task_props, sorted(task_props)
    assert set(task_props) == {
        "id",
        "title",
        "requirement_ids",
        "story_ids",
        "depends_on",
        "optional",
        "done",
    }
    # Strands inlines `$defs` into the item schema it hands Bedrock.
    task_spec = StructuredOutputTool(TaskDetails).tool_spec["inputSchema"]["json"]
    spec_props = task_spec["properties"]["tasks"]["items"]["properties"]
    assert "steps" not in spec_props, sorted(spec_props)

    assert TaskDetails(tasks=[_task()]).tasks[0].steps == []
    assert TaskDetails(tasks=[_task(steps=[])]).tasks[0].steps == []
    assert TaskDetails(tasks=[_task(steps=None)]).tasks[0].steps == []
    with pytest.raises(ValidationError) as excinfo:
        TaskDetails(tasks=[_task(steps=["x"])])
    error = _one_error(excinfo.value)
    assert error["loc"] == ("tasks", 0, "steps")
    assert "0" in error["msg"]

    # The in-process coercion of a plain `Task` (`segments._as_authored`, a test stand-in's path; the
    # SDK hands dicts) is refused the same way — the `loc` names the field, without the index the
    # before-validator does not have.
    with pytest.raises(ValidationError) as coerced:
        TaskDetails(tasks=[Task(**_task(steps=["x"]))])
    assert _one_error(coerced.value)["loc"][-1] == "steps"


def test_the_detail_models_hold_authored_items() -> None:
    """The items a detail call returns are the authored subclasses — `assemble_*` accepts them as
    `UserStory`/`Task` instances — and the registry still names `StoryDetails`/`TaskDetails`, which is
    what the Guardrail's output-tool allowlist matches on (`model.__name__`)."""
    assert type(StoryDetails(stories=[_story()]).stories[0]) is AuthoredStory
    assert type(TaskDetails(tasks=[_task()]).tasks[0]) is AuthoredTask
    assert [m.__name__ for m in segment_output_models("architect_design")] == [
        "DesignSketch",
        "StoryDetails",
        "DescriptionRewrite",  # the lone length re-ask's answer
        "StoryFieldsRewrite",  # the lone ask over identifier fields
        "ReachAnswer",  # the one look at the finished design
        "ScopeFollowup",  # the one ask after the scope rounds
    ]
    assert [m.__name__ for m in segment_output_models("developer")] == ["PlanSketch", "TaskDetails"]


# --- the artifact models stay total over the recorded corpus ---------------------------------------


def test_the_artifact_models_and_loaders_stay_uncapped() -> None:
    """A 5,000-char description and a 14-step task load through `UserStory`/`Task` and through the
    `Design`/`TaskPlan` loaders every gate and sweep uses; `Task.steps` may also be empty or `None`.
    """
    long_description = "x" * 5_000
    many_steps = [f"step {i}" for i in range(14)]

    assert len(UserStory(**_story(description=long_description)).description) == 5_000
    assert len(Task(**_task(steps=many_steps)).steps) == 14
    assert Task(**_task(steps=[])).steps == []
    assert Task(**_task(steps=None)).steps == []

    design = Design.model_validate(
        {
            "markdown": "# Design",
            "stories": [_story(description="y" * 3_000)],
            "guidance": _guidance(),
            "blast_radius": _blast_radius(),
        }
    )
    assert len(design.stories[0].description) == 3_000
    plan = TaskPlan.model_validate(
        {
            "markdown": "# Tasks\n\n- [ ] T1\n",
            "tasks": [_task(steps=many_steps)],
            "guidance": _guidance(),
            "blast_radius": _blast_radius(),
        }
    )
    assert len(plan.tasks[0].steps) == 14


def test_recorded_plans_with_steps_still_load_and_render() -> None:
    """A recorded plan may carry up to sixteen steps per task; it loads
    through `TaskPlan` and `render_tasks` prints every step beneath its line, while a task without
    steps renders as its one checklist line — the `## Tasks` the gate writes is unchanged either way.
    """
    many_steps = [f"step {i}" for i in range(14)]
    plan = TaskPlan.model_validate(
        {
            "markdown": "# Tasks",
            "tasks": [
                _task(id="T1", steps=many_steps),
                _task(id="T2", title="Add the test", depends_on=["T1"]),
            ],
            "guidance": _guidance(),
            "blast_radius": _blast_radius(),
        }
    )
    assert [len(t.steps) for t in plan.tasks] == [14, 0]
    rendered = render_tasks(plan)
    assert "    1. step 0" in rendered and "    14. step 13" in rendered
    task_lines = rendered.split("## Tasks", 1)[1].splitlines()
    t2 = next(i for i, line in enumerate(task_lines) if line.startswith("- [ ] T2."))
    assert task_lines[t2] == "- [ ] T2. Add the test — stories S-1 — requirements R-1"
    assert task_lines[t2 + 1] == "    - depends on: T1", "no step line between the two"


# --- the schema the model reads --------------------------------------------------------------------


def test_the_output_schema_advertises_the_caps() -> None:
    """The model reads the schema, not the validator: `maxLength` / `maxItems`
    are in the JSON schema and each field's description states the limit and the layer rule. The
    SDK's `_TOOL_SPEC_CACHE` is keyed by class, so the spec it hands Bedrock carries them too."""
    story_schema = StoryDetails.model_json_schema()
    story_props = story_schema["$defs"]["AuthoredStory"]["properties"]
    assert story_props["description"]["maxLength"] == 2_400
    assert "2400" in story_props["description"]["description"].replace(",", "")
    assert "code" in story_props["description"]["description"].lower()

    task_schema = TaskDetails.model_json_schema()
    task_props = task_schema["$defs"]["AuthoredTask"]["properties"]
    assert "steps" not in task_props, "a field the model is not shown cannot be padded"

    spec = StructuredOutputTool(StoryDetails).tool_spec
    assert spec["name"] == "StoryDetails"
    assert "2400" in str(spec["inputSchema"])
    task_spec = StructuredOutputTool(TaskDetails).tool_spec
    assert task_spec["name"] == "TaskDetails"
    task_items = task_spec["inputSchema"]["json"]["properties"]["tasks"]["items"]
    assert "steps" not in task_items["properties"], "nor in the spec Bedrock is handed"

    # The artifact models' schemas carry no caps.
    assert "maxLength" not in UserStory.model_json_schema()["properties"]["description"]
    assert "maxItems" not in Task.model_json_schema()["properties"]["steps"]
    assert "minItems" not in Task.model_json_schema()["properties"]["steps"]


class _Context:
    """The one method `StructuredOutputTool.stream` calls on its `structured_output_context`."""

    def __init__(self) -> None:
        self.stored: list[tuple[str, Any]] = []

    def store_result(self, tool_use_id: str, result: Any) -> None:
        self.stored.append((tool_use_id, result))


async def _tool_result(model: type[Any], tool_input: dict[str, Any]) -> dict[str, Any]:
    context = _Context()
    events = [
        event
        async for event in StructuredOutputTool(model).stream(
            {"toolUseId": "tu-1", "name": model.__name__, "input": tool_input},
            {},
            structured_output_context=context,
        )
    ]
    assert len(events) == 1
    result: dict[str, Any] = events[-1].tool_result
    return result


@pytest.mark.asyncio
async def test_the_sdk_reports_the_field_and_the_cap_to_the_model() -> None:
    """Strands turns the `ValidationError` into a tool result of `status: error` whose text names the
    field path and the cap — the text the model reads in the same conversation before it retries."""
    result = await _tool_result(
        StoryDetails, {"stories": [_story(description="x" * (DESCRIPTION_MAX_CHARS + 1))]}
    )
    assert result["status"] == "error"
    text = result["content"][0]["text"]
    assert text.startswith("Validation failed for StoryDetails.")
    assert "Field 'stories -> 0 -> description'" in text
    # The length sent, the cap and the overage, not the cap alone.
    assert "2,401 characters" in text and "the cap is 2,400 characters" in text
    assert "1 character over" in text

    result = await _tool_result(TaskDetails, {"tasks": [_task(steps=["add the route"])]})
    assert result["status"] == "error"
    text = result["content"][0]["text"]
    assert "Field 'tasks -> 0 -> steps'" in text
    assert "0" in text

    ok = await _tool_result(TaskDetails, {"tasks": [_task()]})
    assert ok["status"] == "success"
    ok = await _tool_result(TaskDetails, {"tasks": [_task(steps=[])]})
    assert ok["status"] == "success"
