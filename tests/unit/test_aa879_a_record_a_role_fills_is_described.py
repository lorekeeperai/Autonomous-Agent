"""A record a role must fill is described in the tool that asks for it.

1. Each field of the guidance record has a description of its own;
2. a Developer child's plan sketch describes the two records it nests bare (no stub
   `The guidance` / `The verification`);
3. a description on an optional field whose type is a model replaces that model's docstring in
   the tool, so a rule written only in the docstring is lost there as it is for a bare field: the
   sweep reads every output tool and every nested model at any depth, bare, optional or in a
   list.

The optional guidance record of a requirement set states all three rules in its field, two of
them in its own words: `NESTED_RULES_IN_OTHER_WORDS` declares the wording.
"""

import inspect
import json
import types
import typing
from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from autonomous_agent import contracts
from autonomous_agent.contracts import (
    GUIDANCE_RECORD_DESCRIPTION,
    NESTED_MODEL_RULES,
    Design,
    GuidanceRecord,
    RequirementSet,
    TaskPlan,
    Verification,
)
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.nodes import segments
from autonomous_agent.nodes.segments import DesignSketch, PlanSketch, segment_output_models
from autonomous_agent.nodes.test_preflight import PreflightReport
from autonomous_agent.roles.factory import INTEGRATION_OUTPUT_MODEL, ROLE_OUTPUT_MODELS
from tests.harness.recorded_runs import run_dirs

#: Each tool's size without the guidance record's field descriptions, its size with them, and
#: the ceiling it is held under.
SIZES: dict[str, tuple[int, int, int]] = {
    "RequirementSet": (5_901, 6_406, 6_450),
    "Design": (11_824, 12_329, 12_350),
    "DesignSketch": (7_557, 8_062, 8_100),
    "StoryDetails": (7_985, 7_985, 7_985),
    "DescriptionRewrite": (695, 695, 695),
    "StoryFieldsRewrite": (1_971, 1_971, 1_971),
    "ReachAnswer": (7_691, 7_691, 7_691),  # no guidance record
    "ScopeFollowup": (3_022, 3_022, 3_022),  # no guidance record
    "TaskPlan": (10_176, 10_681, 10_700),
    "PlanSketch": (8_638, 9_496, 9_550),
    "TaskDetails": (1_182, 1_182, 1_182),
    "IntegrationReport": (2_790, 2_790, 2_790),
    "ResearchDigest": (3_801, 3_801, 3_801),
    "PreflightReport": (2_200, 2_200, 2_200),
}

GUIDANCE_FIELDS = ("queries", "sources", "fallback_used", "fallback_file", "summary")


def output_models() -> list[type[BaseModel]]:
    """Every model a role is asked for through an output tool, found from the code."""
    models: list[type[BaseModel]] = []
    for role, model in ROLE_OUTPUT_MODELS.items():
        models += [model, *segment_output_models(role)]
    models += [INTEGRATION_OUTPUT_MODEL, ResearchDigest, PreflightReport]
    return list(dict.fromkeys(models))


def _spec(model: type[BaseModel]) -> dict[str, Any]:
    return dict(StructuredOutputTool(model).tool_spec)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _text(model: type[BaseModel]) -> str:
    return _flat(json.dumps(_spec(model), ensure_ascii=False).replace("\\n", " "))


def _doc(model: type[BaseModel]) -> str:
    return _flat(inspect.cleandoc(model.__doc__ or ""))


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _models_in(arg)]


def _kind(annotation: Any, nested: type[BaseModel]) -> str:
    """How a field nests `nested`: `bare` (the model itself), `optional` (the model or nothing),
    `list` (any container of it)."""
    if annotation is nested:
        return "bare"
    union = typing.get_origin(annotation) in (typing.Union, types.UnionType)
    return "optional" if union and nested in typing.get_args(annotation) else "list"


def every_nested(model: type[BaseModel]) -> list[tuple[str, type[BaseModel], str]]:
    """`(dotted field path, model, kind)` of every model a field of `model` nests, at any depth."""
    found: list[tuple[str, type[BaseModel], str]] = []
    todo: list[tuple[str, type[BaseModel]]] = [("", model)]
    seen: set[type[BaseModel]] = {model}
    while todo:
        prefix, holder = todo.pop()
        for name, field in holder.model_fields.items():
            path = f"{prefix}{name}"
            for nested in _models_in(field.annotation):
                found.append((path, nested, _kind(field.annotation, nested)))
                if nested not in seen:
                    seen.add(nested)
                    todo.append((f"{path}.", nested))
    return found


def _rules(model: type[BaseModel]) -> tuple[str, ...] | None:
    for base in model.__mro__:
        if base in NESTED_MODEL_RULES:
            return NESTED_MODEL_RULES[base]
    return None


def _guidance_objects(node: Any) -> list[dict[str, Any]]:
    """Every object of a tool's schema that is the guidance record: the one with its five fields."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict) and set(properties) == set(GUIDANCE_FIELDS):
            found.append(properties)
        for value in node.values():
            found.extend(_guidance_objects(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_guidance_objects(value))
    return found


class _Row(BaseModel):
    """A row keeps its title short."""

    title: str


class _Sheet(BaseModel):
    """A sheet of rows."""

    foot: _Row | None = None
    named_foot: _Row | None = Field(default=None, description="The row that closes the sheet.")
    rows: list[_Row] = Field(min_length=1)
    named_rows: list[_Row] = Field(default_factory=list, description="The rows of the sheet.")


def test_a_description_on_an_optional_model_field_replaces_the_models_docstring() -> None:
    """The library's behaviour, on synthetic models: an optional model field carries the model's
    docstring only when the field has no description of its own; a list carries it either way.
    When a release of the library carries both, this fails and the optional half of the sweep
    can go."""
    properties = _spec(_Sheet)["inputSchema"]["json"]["properties"]
    doc = "A row keeps its title short."
    assert properties["foot"]["description"] == doc
    assert properties["named_foot"]["description"] == "The row that closes the sheet."
    assert doc not in json.dumps(properties["named_foot"])
    assert properties["rows"]["items"]["description"] == doc
    assert properties["named_rows"]["description"] == "The rows of the sheet."
    assert properties["named_rows"]["items"]["description"] == doc
    assert [(path, kind) for path, _, kind in every_nested(_Sheet)] == [
        ("foot", "optional"),
        ("named_foot", "optional"),
        ("rows", "list"),
        ("named_rows", "list"),
    ]


def test_every_field_of_the_guidance_record_is_described_in_every_tool_that_asks_for_it() -> None:
    described = {name: GuidanceRecord.model_fields[name].description for name in GUIDANCE_FIELDS}
    assert list(GuidanceRecord.model_fields) == list(GUIDANCE_FIELDS)
    for name, description in described.items():
        assert description and len(description) <= 130, name
        # Estate-neutral, and no history.
        for word in ("2026", "AA-", "Since ", "no longer", "Lorekeeper"):
            assert word not in description, (name, word)
    # What goes in each field, and the rule the record's validators hold it to.
    assert "you actually ran" in described["queries"] and "at least one" in described["queries"]
    assert "at least one when `fallback_used` is false" in described["sources"]
    assert "steering file" in described["fallback_used"]
    assert "required when `fallback_used` is true" in described["fallback_file"]
    assert "What the guidance said" in described["summary"]
    assert "never empty" in described["summary"]
    asked: set[str] = set()
    for model in output_models():
        for properties in _guidance_objects(_spec(model)):
            asked.add(model.__name__)
            for name, description in described.items():
                assert properties[name].get("description") == description, (model.__name__, name)
    assert asked == {"RequirementSet", "Design", "DesignSketch", "TaskPlan", "PlanSketch"}


def test_a_childs_plan_sketch_describes_the_two_records_it_showed_stubs_for() -> None:
    text = _text(PlanSketch)
    assert '"description": "The guidance"' not in text
    assert '"description": "The verification"' not in text
    properties = _spec(PlanSketch)["inputSchema"]["json"]["properties"]
    assert properties["guidance"]["description"] == GUIDANCE_RECORD_DESCRIPTION
    assert _flat(properties["verification"]["description"]).startswith(_doc(Verification)[:-1])
    assert "Leave the defaults when you ran no build" in properties["verification"]["description"]
    # No exemption: the sketch states the rules in the registry's words.
    assert not hasattr(segments, "PLAN_SKETCH_RULES_ELSEWHERE")
    for rule in (*NESTED_MODEL_RULES[GuidanceRecord], *NESTED_MODEL_RULES[Verification]):
        assert rule in text, rule


def test_every_nested_models_rules_reach_the_tool_however_it_is_nested() -> None:
    other_words: dict[tuple[str, str], tuple[str, ...]] = contracts.NESTED_RULES_IN_OTHER_WORDS
    not_carried: set[tuple[str, str, str]] = set()
    used: set[tuple[str, str]] = set()
    for model in output_models():
        name, text = model.__name__, _text(model)
        for path, nested, kind in every_nested(model):
            doc = _doc(nested)
            if not doc:
                continue  # nothing to carry
            rules = _rules(nested)
            if doc not in text:
                not_carried.add((name, path, kind))
                # A docstring the tool does not carry states its rules in the registry, so the
                # next model nested this way is a decision and not an omission.
                assert rules is not None, (name, path, nested.__name__)
            if rules is None:
                continue
            words = other_words.get((name, path))
            if words is None:
                for rule in rules:
                    assert rule in text, (name, path, rule)
            else:
                used.add((name, path))
                # One phrase of the tool's own per rule, and the entry is needed.
                assert len(words) == len(rules), (name, path)
                for phrase in words:
                    assert phrase in text, (name, path, phrase)
                assert not all(rule in text for rule in rules), (name, path)
            # And the field says what the record is: no stub stands where the docstring would.
            assert f'"description": "The {path.rsplit(".", 1)[-1]}"' not in text, (name, path)
    assert used == set(other_words) == {("RequirementSet", "guidance")}
    # Every place a docstring is not carried, the optional one included.
    assert not_carried == {
        ("RequirementSet", "guidance", "optional"),
        ("Design", "blast_radius", "bare"),
        ("DesignSketch", "blast_radius", "bare"),
        ("TaskPlan", "blast_radius", "bare"),
        ("TaskPlan", "verification", "bare"),
        ("PlanSketch", "blast_radius", "bare"),
    }


def test_each_tool_grew_by_the_descriptions_and_by_nothing_else() -> None:
    models = output_models()
    assert {m.__name__ for m in models} == set(SIZES)
    fields = sum(
        len(json.dumps(GuidanceRecord.model_fields[name].description)) + len('"description": , ')
        for name in GUIDANCE_FIELDS
    )
    for model in models:
        name = model.__name__
        before, after, ceiling = SIZES[name]
        size = len(json.dumps(_spec(model)))
        assert size == after <= ceiling, (name, size)
        assert ceiling - after <= 70, name
        if name == "PlanSketch":
            continue
        assert after - before in (0, fields), (name, after - before, fields)
    # A child's sketch: the five field descriptions and its two stub fields' descriptions.
    before, after, _ = SIZES["PlanSketch"]
    properties = _spec(PlanSketch)["inputSchema"]["json"]["properties"]
    stubs = len('"The guidance"') + len('"The verification"')
    added = sum(
        len(json.dumps(properties[name]["description"])) for name in ("guidance", "verification")
    )
    assert after - before == fields + added - stubs


def test_what_a_validator_reads_did_not_move() -> None:
    fields = GuidanceRecord.model_fields
    assert [(n, f.is_required()) for n, f in fields.items()] == [
        ("queries", True),
        ("sources", False),
        ("fallback_used", True),
        ("fallback_file", False),
        ("summary", True),
    ]
    assert fields["sources"].default_factory is list and fields["fallback_file"].default is None
    assert [len(fields[name].metadata) for name in GUIDANCE_FIELDS] == [1, 0, 0, 0, 1]
    for model in (Design, DesignSketch, TaskPlan, PlanSketch):
        field = model.model_fields["guidance"]
        assert field.annotation is GuidanceRecord and field.is_required(), model.__name__
    field = PlanSketch.model_fields["verification"]
    assert field.annotation is Verification and not field.is_required()
    assert field.default_factory is Verification
    record = {"queries": ["q"], "fallback_used": True, "fallback_file": "f.md", "summary": "s"}
    assert GuidanceRecord.model_validate(record).model_dump() == {**record, "sources": []}
    assert GuidanceRecord.model_validate({**record, "sources": None}).sources == []
    for refused in (
        {**record, "queries": []},
        {**record, "summary": ""},
        {**record, "fallback_file": None},
        {**record, "fallback_used": False},
    ):
        with pytest.raises(ValidationError):
            GuidanceRecord.model_validate(refused)


def _recorded(name: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for run in run_dirs():
        for aa_run in run.aa_runs():
            for path in sorted(aa_run.rglob(name)):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except OSError, ValueError:
                    continue
                if isinstance(data, dict):
                    found.append(data)
    return found


@pytest.mark.parametrize(
    ("name", "model"),
    [("requirements.json", RequirementSet), ("design.json", Design), ("tasks.json", TaskPlan)],
)
def test_every_recorded_artifact_holds_the_records_it_recorded(
    name: str, model: type[BaseModel]
) -> None:
    """Every recorded artifact the model accepts loads to the guidance and verification records
    it recorded, and its dump loads to the same record again: a description is not a rule."""
    artifacts = _recorded(name)
    if not artifacts:
        pytest.skip(f"no recorded run holds a {name}")
    accepted = 0
    for artifact in artifacts:
        try:
            loaded = model.model_validate(artifact)
        except ValidationError:
            continue
        accepted += 1
        dumped = loaded.model_dump(mode="json")
        assert model.model_validate(dumped).model_dump(mode="json") == dumped
        guidance = artifact.get("guidance")
        if guidance is not None:
            assert dumped["guidance"] == GuidanceRecord.model_validate(guidance).model_dump()
            for key, value in guidance.items():
                if value is not None:
                    assert dumped["guidance"][key] == value, (name, key)
        if name == "tasks.json":
            # The plan a child's sketch feeds: the sketch loads the same two records.
            sketch = PlanSketch.model_validate(
                {
                    "markdown": artifact.get("markdown") or "Overview.",
                    "tasks": [
                        {
                            "id": task["id"],
                            "title": task["title"],
                            "requirement_ids": task.get("requirement_ids") or ["R1"],
                            "story_ids": task.get("story_ids") or [],
                            "intent": "Write it.",
                        }
                        for task in artifact["tasks"]
                    ],
                    "guidance": guidance,
                    "blast_radius": {
                        "changed": [],
                        "impacts": [],
                        "summary": "Additive: nothing changed.",
                    },
                    "verification": artifact.get("verification"),
                }
            )
            assert sketch.guidance == loaded.guidance
            assert sketch.verification == loaded.verification
    assert accepted, name
