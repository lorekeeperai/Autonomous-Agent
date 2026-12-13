"""A rule written in the docstring of a model an output tool nests as a bare field
reaches the role that fills the tool in.

The library that builds an output tool from a model carries a nested model's docstring when the
field is optional (`Model | None`) or a list of the model, and drops it when the field's type is
the model itself: the field's own description stands there, or - when it has none - the stub
`The <field>`. So a rule stated only in such a model's docstring is not shown to the role.

The blast-radius record's definition is stated by every nesting field in its artifact's own
terms, and the verification record's by the whole plan's field. A design, a design sketch and a
whole plan state the guidance record's rules; a Developer child's plan sketch describes its
guidance and verification fields, and every field of the guidance record has a description of its
own in every tool. The sweep of every nesting - bare, optional, in a list - is
`test_aa879_a_record_a_role_fills_is_described.py`. `SIZES` below holds each tool's size without
those rules and its ceiling.
"""

import inspect
import json
import typing
from typing import Any

from pydantic import BaseModel, Field
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from autonomous_agent.contracts import (
    GUIDANCE_RECORD_DESCRIPTION,
    NESTED_MODEL_RULES,
    BlastRadius,
    Design,
    GuidanceRecord,
    TaskPlan,
    Verification,
)
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.nodes.segments import (
    DesignSketch,
    PlanSketch,
    TaskDetails,
    segment_output_models,
)
from autonomous_agent.nodes.test_preflight import PreflightReport
from autonomous_agent.roles.factory import INTEGRATION_OUTPUT_MODEL, ROLE_OUTPUT_MODELS

#: Each tool's size without the nested rules and the largest it may be with them.
SIZES: dict[str, tuple[int, int]] = {
    "RequirementSet": (5_901, 6_450),
    "Design": (11_589, 12_350),
    "DesignSketch": (7_322, 8_100),
    "StoryDetails": (7_985, 7_985),
    "DescriptionRewrite": (695, 695),
    "StoryFieldsRewrite": (1_971, 1_971),
    "ReachAnswer": (7_691, 7_691),  # it nests no record
    "ScopeFollowup": (3_022, 3_022),  # it nests no record
    "TaskPlan": (9_941, 10_700),
    "PlanSketch": (8_638, 9_550),
    "TaskDetails": (1_182, 1_182),
    "IntegrationReport": (2_790, 2_790),
    "ResearchDigest": (3_801, 3_801),
    "PreflightReport": (2_200, 2_200),
}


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


def bare_nested(model: type[BaseModel]) -> list[tuple[str, type[BaseModel]]]:
    """`(dotted field path, model)` of every field, at any depth, whose type is a model itself -
    not optional, not a list: the nesting whose docstring the library may drop."""
    found: list[tuple[str, type[BaseModel]]] = []
    todo: list[tuple[str, type[BaseModel]]] = [("", model)]
    seen: set[type[BaseModel]] = {model}
    while todo:
        prefix, holder = todo.pop()
        for name, field in holder.model_fields.items():
            path = f"{prefix}{name}"
            if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
                found.append((path, field.annotation))
            for nested in _models_in(field.annotation):
                if nested not in seen:
                    seen.add(nested)
                    todo.append((f"{path}.", nested))
    return found


def _rules(model: type[BaseModel]) -> tuple[str, ...] | None:
    """The registered rules of `model`: its own entry, or the entry of the class it shortens."""
    for base in model.__mro__:
        if base in NESTED_MODEL_RULES:
            return NESTED_MODEL_RULES[base]
    return None


class _Row(BaseModel):
    """A row keeps its title short."""

    title: str


class _Sheet(BaseModel):
    """A sheet of rows."""

    head: _Row
    named: _Row = Field(description="The row that names the sheet.")
    foot: _Row | None = None
    rows: list[_Row] = Field(min_length=1)


def test_the_library_drops_the_docstring_of_a_model_nested_as_a_bare_field() -> None:
    """The behaviour the registry exists for, on synthetic models: when a release of the library
    carries the docstring, this fails and the registry can go."""
    properties = _spec(_Sheet)["inputSchema"]["json"]["properties"]
    assert properties["head"]["description"] == "The head"
    assert properties["named"]["description"] == "The row that names the sheet."
    assert properties["foot"]["description"] == "A row keeps its title short."
    assert "A row keeps its title short." in json.dumps(properties["rows"])
    assert bare_nested(_Sheet) == [("head", _Row), ("named", _Row)]


def test_every_bare_nested_models_rules_reach_the_tool_that_nests_it() -> None:
    models = output_models()
    assert {m.__name__ for m in models} == set(SIZES)
    swept: set[tuple[str, str]] = set()
    for model in models:
        name, text = model.__name__, _text(model)
        for path, nested in bare_nested(model):
            if not _doc(nested):
                continue  # nothing to carry
            swept.add((name, path))
            rules = _rules(nested)
            # A model nested this way states its rules in the registry, so the next one added
            # is a decision and not an omission.
            assert rules is not None, (name, path, nested.__name__)
            for rule in rules:
                assert rule in text, (name, path, rule)
            # And its field says what it is: no stub stands where the docstring would.
            assert f'"description": "The {path.rsplit(".", 1)[-1]}"' not in text, (name, path)
    assert swept == {
        ("Design", "guidance"),
        ("Design", "blast_radius"),
        ("DesignSketch", "guidance"),
        ("DesignSketch", "blast_radius"),
        ("TaskPlan", "guidance"),
        ("TaskPlan", "blast_radius"),
        ("TaskPlan", "verification"),
        ("PlanSketch", "guidance"),
        ("PlanSketch", "blast_radius"),
        ("PlanSketch", "verification"),
    }


def test_the_registry_holds_the_docstrings_own_rules() -> None:
    assert set(NESTED_MODEL_RULES) == {GuidanceRecord, BlastRadius, Verification}
    # The guidance record's rules are its docstring's, and the description the tools carry is
    # that docstring: one text, two places a tool can take it from.
    assert _doc(GuidanceRecord) == GUIDANCE_RECORD_DESCRIPTION
    for rule in NESTED_MODEL_RULES[GuidanceRecord]:
        assert rule in GUIDANCE_RECORD_DESCRIPTION, rule
    assert len(NESTED_MODEL_RULES[GuidanceRecord]) == 3
    for model in (Design, DesignSketch, TaskPlan):
        assert GUIDANCE_RECORD_DESCRIPTION in _text(model), model.__name__
        assert '"description": "The guidance"' not in _text(model), model.__name__
    # No history, no estate's name in what was added.
    for word in ("2026", "AA-", "Since ", "no longer"):
        assert word not in GUIDANCE_RECORD_DESCRIPTION


def test_each_tool_is_the_size_it_was_but_for_the_rules_added() -> None:
    for model in output_models():
        name = model.__name__
        before, ceiling = SIZES[name]
        size = len(json.dumps(_spec(model)))
        assert size <= ceiling, (name, size)
        if ceiling == before:
            assert size == before, (name, size)
        else:
            # One description of the guidance record at most, the descriptions of the record's
            # five fields, and for a child's sketch its verification field's.
            grown = (
                len(GUIDANCE_RECORD_DESCRIPTION) + 40 + 505 + (160 if name == "PlanSketch" else 0)
            )
            assert 505 <= size - before <= grown, (name, size)


def test_a_childs_sketch_states_the_rules_itself() -> None:
    """A child's sketch states the rules of its two records itself: no exemption."""
    assert len(json.dumps(_spec(TaskDetails))) == 1_182
    tool = _text(PlanSketch)
    for model in (GuidanceRecord, Verification):
        for rule in NESTED_MODEL_RULES[model]:
            assert rule in tool, rule


def test_what_a_validator_reads_did_not_move() -> None:
    record = {"queries": ["q"], "fallback_used": True, "fallback_file": "f.md", "summary": "s"}
    for model in (Design, DesignSketch, TaskPlan, PlanSketch):
        field = model.model_fields["guidance"]
        assert field.annotation is GuidanceRecord and field.is_required(), model.__name__
        assert field.description == GUIDANCE_RECORD_DESCRIPTION
    assert GuidanceRecord.model_validate(record).fallback_file == "f.md"
