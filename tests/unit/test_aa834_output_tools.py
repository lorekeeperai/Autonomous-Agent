"""An output tool carries what the role fills in - no shared docstring, no generated title,
no estate's names - and it is the tool the structured-output library builds from the model.

A root model's docstring is carried once (the tool's description), and a nested model's
description is written for the model that fills it in, not for a reader of the source.
"""

import inspect
import json
import re
import typing
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool
from strands.tools.structured_output.structured_output_utils import convert_pydantic_to_tool_spec

import autonomous_agent
from autonomous_agent.contracts import (
    TOOL_DOCSTRING_MAX_CHARS,
    root_tool_schema,
    tool_schema,
)
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.nodes.segments import segment_output_models
from autonomous_agent.nodes.test_preflight import PreflightReport
from autonomous_agent.roles.factory import INTEGRATION_OUTPUT_MODEL, ROLE_OUTPUT_MODELS

#: The names an example may give a service: none of them an estate's.
SYNTHETIC_SERVICES = {"orders-service", "billing-service", "reports-ui", "orders", "billing"}

#: Each tool's unbounded size and the ceiling it is held under. The tools that nest the
#: blast-radius record or Business's guidance record state the rules of those records (a
#: bare-nested record's docstring is not carried), the guidance record's five fields are
#: described in each tool that nests it, and a child's plan sketch describes its guidance and
#: verification fields.
SIZES: dict[str, tuple[int, int]] = {
    "RequirementSet": (7_367, 6_450),
    "Design": (13_884, 12_350),
    "DesignSketch": (8_348, 8_100),
    "StoryDetails": (9_105, 8_000),
    "DescriptionRewrite": (817, 750),
    "StoryFieldsRewrite": (2_095, 2_050),
    # The answer of the one look at a finished design.
    "ReachAnswer": (7_949, 7_700),
    # The answer of the one ask after the scope rounds (its first figure is nominal).
    "ScopeFollowup": (3_051, 3_050),
    "TaskPlan": (16_779, 10_700),
    "PlanSketch": (8_504, 9_550),
    "TaskDetails": (1_475, 1_250),
    "IntegrationReport": (10_931, 2_950),
    "ResearchDigest": (4_412, 4_150),
    "PreflightReport": (2_636, 2_250),
}


def output_models() -> list[type[BaseModel]]:
    """Every model a role is asked for through an output tool."""
    models: list[type[BaseModel]] = []
    for role, model in ROLE_OUTPUT_MODELS.items():
        models += [model, *segment_output_models(role)]
    models += [INTEGRATION_OUTPUT_MODEL, ResearchDigest, PreflightReport]
    return list(dict.fromkeys(models))


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _models_in(arg)]


def nested_models(model: type[BaseModel]) -> set[type[BaseModel]]:
    """Every model `model`'s fields reach, itself excluded."""
    found: set[type[BaseModel]] = set()
    todo = [model]
    while todo:
        for field in todo.pop().model_fields.values():
            for nested in _models_in(field.annotation):
                if nested not in found:
                    found.add(nested)
                    todo.append(nested)
    return found


def _annotations(node: Any, key: str, *, properties: bool = False) -> list[Any]:
    """Every `key` annotation of a schema; a property named `key` is a field, not one."""
    found: list[Any] = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key and not properties:
                found.append(value)
            found.extend(_annotations(value, key, properties=name == "properties"))
    elif isinstance(node, list):
        for value in node:
            found.extend(_annotations(value, key))
    return found


def _doc(model: type[BaseModel]) -> str:
    return inspect.cleandoc(model.__doc__ or "")


def test_no_output_tool_carries_a_shared_docstring_or_writes_a_private_store() -> None:
    models = output_models()
    assert {m.__name__ for m in models} == set(SIZES)
    for model in models:
        name = model.__name__
        spec = StructuredOutputTool(model).tool_spec
        schema = spec["inputSchema"]["json"]
        # The tool a request carries is the one the library builds from the model: nothing is
        # put in its place.
        assert schema == convert_pydantic_to_tool_spec(model)["inputSchema"]["json"], name
        # The root's docstring is the tool's description, once.
        assert _doc(model) and " ".join(_doc(model).split()) in " ".join(
            spec["description"].split()
        )
        assert "description" not in schema, name
        assert model.model_config.get("json_schema_extra") is root_tool_schema, name
        assert not _annotations(schema, "title"), name
        for nested in nested_models(model):
            assert nested.model_config.get("json_schema_extra") is tool_schema, nested.__name__
        for reached in (model, *nested_models(model)):
            doc = _doc(reached)
            assert len(doc) <= TOOL_DOCSTRING_MAX_CHARS, (reached.__name__, len(doc))
            assert "\n\n" not in doc, reached.__name__
        before, ceiling = SIZES[name]
        assert len(json.dumps(spec)) <= ceiling, (name, len(json.dumps(spec)))
        assert ceiling < before or name == "PlanSketch", name
    # No module of the package names the library's store of built definitions.
    for source in Path(autonomous_agent.__file__).parent.rglob("*.py"):
        assert "_TOOL_SPEC_CACHE" not in source.read_text(encoding="utf-8"), source.name


def test_the_rules_a_docstring_stated_are_still_stated() -> None:
    def text(model: type[BaseModel]) -> str:
        # A docstring's line breaks are in the description as written.
        dumped = json.dumps(StructuredOutputTool(model).tool_spec).replace("\\n", " ")
        return " ".join(dumped.split())

    by_name = {m.__name__: m for m in output_models()}
    for name, rules in {
        # `GuidanceRecord._coherent`, read by Business where the record is optional.
        "RequirementSet": ("`fallback_file`", "`sources` non-empty", "needs `blocked_reason`"),
        # `Implementation`: the two path claims; `TaskPlan._coherent`.
        "TaskPlan": ("did not exist before the run", "needs `implementation` attached"),
        "PlanSketch": ("did not exist before the run", "Every changed id must be here"),
        "DesignSketch": ("Every changed id must appear here", "refuses the whole artifact"),
        "IntegrationReport": ("`compiled` whether the code compiled", "Leave this null"),
    }.items():
        for rule in rules:
            assert rule in text(by_name[name]), (name, rule)


def test_examples_name_synthetic_services_only() -> None:
    text = " ".join(json.dumps(StructuredOutputTool(m).tool_spec) for m in output_models())
    spaces = {space.split("@")[0] for space in re.findall(r"[\w.-]+@[a-z]+", text)}
    assert spaces and spaces <= SYNTHETIC_SERVICES, spaces - SYNTHETIC_SERVICES
    roots = {path.split("/")[0] for path in re.findall(r"[\w.-]+/src/[\w./-]*", text)}
    assert roots and roots <= SYNTHETIC_SERVICES, roots - SYNTHETIC_SERVICES
    named = set(re.findall(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:service|svc|ui|api)\b", text))
    assert named <= SYNTHETIC_SERVICES, named - SYNTHETIC_SERVICES


class _Row(BaseModel):
    """One row."""

    title: str = Field(min_length=1, description="The row's title.", examples=["a"])
    count: int = Field(default=0, ge=0)


class _Sheet(BaseModel):
    """A sheet of rows."""

    rows: list[_Row] = Field(min_length=1)
    head: _Row
    note: str | None = Field(default=None, max_length=5, pattern="^[a-z]*$")


class _HookedRow(_Row):
    """One row."""

    model_config = ConfigDict(json_schema_extra=tool_schema)


class _HookedSheet(BaseModel):
    """A sheet of rows."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    rows: list[_HookedRow] = Field(min_length=1)
    head: _HookedRow
    note: str | None = Field(default=None, max_length=5, pattern="^[a-z]*$")


def _structure(node: Any, *, properties: bool = False) -> Any:
    if isinstance(node, dict):
        return {
            key.replace("_Hooked", "_"): _structure(value, properties=key == "properties")
            for key, value in node.items()
            if properties or key not in ("title", "description")
        }
    if isinstance(node, list):
        return [_structure(value) for value in node]
    if isinstance(node, str):
        return node.replace("_Hooked", "_")
    return node


def test_the_hooks_drop_titles_and_the_root_description_and_nothing_a_validator_reads() -> None:
    plain, hooked = _Sheet.model_json_schema(), _HookedSheet.model_json_schema()
    assert _annotations(plain, "title") and plain["description"] == "A sheet of rows."
    assert not _annotations(hooked, "title") and "description" not in hooked
    # A field named `title` stays, with its own description and example; a nested model keeps
    # its description.
    row = hooked["$defs"]["_HookedRow"]
    assert row["description"] == "One row."
    assert row["properties"]["title"] == {
        "description": "The row's title.",
        "examples": ["a"],
        "minLength": 1,
        "type": "string",
    }
    assert _structure(hooked) == _structure(plain)
    spec = convert_pydantic_to_tool_spec(_HookedSheet)
    assert spec["description"] == "A sheet of rows."
    plain_spec = convert_pydantic_to_tool_spec(_Sheet)["inputSchema"]["json"]
    assert _structure(spec["inputSchema"]["json"]) == _structure(plain_spec)
    good = {"rows": [{"title": "t"}], "head": {"title": "h", "count": 2}, "note": "ab"}
    for bad in (
        {**good, "rows": []},
        {**good, "note": "AB"},
        {**good, "note": "abcdef"},
        {**good, "head": {"title": ""}},
        {**good, "head": {"title": "h", "count": -1}},
    ):
        for model in (_Sheet, _HookedSheet):
            assert model.model_validate(good).head.count == 2
            with pytest.raises(ValidationError):
                model.model_validate(bad)
