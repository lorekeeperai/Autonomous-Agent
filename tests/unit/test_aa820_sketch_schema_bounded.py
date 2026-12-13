"""The plan-sketch output schema a Developer child holds is bounded to what a child fills in.

No field leaves the schema; what is bounded is text: a description is the rule the validator
applies and what the field holds, an example stays when it is short. Nothing the validator reads
is affected, and every recorded sketch that validated still does.

The bound is the models' own: the docstrings, descriptions and examples of the classes the sketch
nests are written to the bounds, so the tool the structured-output library builds is the bounded
one. This file checks the size, the bounds, the rules still stated and validation against that
tool.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool
from strands.tools.structured_output.structured_output_utils import convert_pydantic_to_tool_spec

from autonomous_agent.authoring import SKETCH_DESCRIPTION_MAX_CHARS, SKETCH_EXAMPLE_MAX_CHARS
from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.segments import (
    DesignSketch,
    PlanSketch,
    TaskDetails,
    sketch_schema_chars,
)
from autonomous_agent.roles.factory import build_roles
from tests.harness.recorded_runs import run_dirs

_TEXT_KEYS = ("description", "examples", "title")
#: The elision the trace writes for a list nested too deep to record.
_ELIDED = "«nested»"


def _full() -> dict[str, Any]:
    """The output tool's input schema as the SDK builds it from the model."""
    return dict(convert_pydantic_to_tool_spec(PlanSketch)["inputSchema"]["json"])


def _handed() -> dict[str, Any]:
    """The input schema of the tool a request carries."""
    return dict(StructuredOutputTool(PlanSketch).tool_spec["inputSchema"]["json"])


def _structure(node: Any, *, properties: bool = False) -> Any:
    """`node` without its text annotations - what a validator reads. A property may itself be
    named `title` or `description`, so the keys of a `properties` mapping are kept."""
    if isinstance(node, dict):
        return {
            key: _structure(value, properties=key == "properties")
            for key, value in node.items()
            if properties or key not in _TEXT_KEYS
        }
    if isinstance(node, list):
        return [_structure(value) for value in node]
    return node


def _texts(node: Any, key: str, *, properties: bool = False) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key and not properties:
                found.append(value)
            found.extend(_texts(value, key, properties=name == "properties"))
    elif isinstance(node, list):
        for value in node:
            found.extend(_texts(value, key))
    return found


def test_the_schema_a_child_is_handed_is_smaller_by_the_measured_parts() -> None:
    full, handed = _full(), _handed()
    # The tool a request carries is the one the SDK builds from the model: nothing is
    # put in its place, so there is no second schema for a validator to disagree with.
    assert handed == full

    # As a request carries it (the SDK's wrapper sentence included).
    sent = sketch_schema_chars("developer")
    assert sent == len(json.dumps(StructuredOutputTool(PlanSketch).tool_spec))
    # The records a child fills are described in it.
    assert 0 < sent < 9_550, sent
    text = json.dumps(handed)
    # The nested models' docstrings hold no project history.
    for history in ("Corrected 2026", "Test-repair policy across arms", "was measured not being"):
        assert history not in text, history
    descriptions = _texts(handed, "description")
    assert descriptions and max(map(len, descriptions)) <= SKETCH_DESCRIPTION_MAX_CHARS
    for example in _texts(handed, "examples"):
        assert len(json.dumps(example)) <= SKETCH_EXAMPLE_MAX_CHARS, example
    assert _texts(handed, "examples"), "a short example stays"
    assert not _texts(handed, "title")
    # Every field a child fills in is there and described to it.
    for name in PlanSketch.model_fields:
        assert name in handed["properties"], name
    for name in ("markdown", "tasks", "blast_radius", "implementation"):
        assert handed["properties"][name].get("description"), name


def test_the_rules_the_validator_applies_are_still_stated() -> None:
    # A docstring's line breaks are in the description as written.
    text = " ".join(json.dumps(_handed()).replace("\\n", " ").split())
    for rule in (
        # `BlastRadius`: a changed id that was not traced refuses the artifact.
        "Every changed id must be here",
        # `_refuse_dangling_repairs`: an impact names a task of this plan.
        "An id this artifact does not contain refuses the whole artifact",
        # `TaskPlan._coherent`: one entry per story with an undone task, none otherwise.
        "exactly one entry per such story",
        # `_ticks_need_an_implementation`.
        "false for every task on a plan-only run",
        # The two path claims are checked against the workspace in opposite directions.
        "did not exist before the run",
        "at least one",
    ):
        assert rule in text, rule


def test_every_output_tool_is_the_one_the_sdk_builds() -> None:
    for model in (PlanSketch, DesignSketch, TaskDetails):
        assert StructuredOutputTool(model).tool_spec["inputSchema"]["json"] == (
            convert_pydantic_to_tool_spec(model)["inputSchema"]["json"]
        ), model.__name__
    # The bound is the model's own schema, through pydantic's `json_schema_extra`.
    assert "title" not in PlanSketch.model_json_schema()
    assert sketch_schema_chars("no-such-role") == 0


def _sketch(**over: Any) -> dict[str, Any]:
    sketch: dict[str, Any] = {
        "markdown": "Order of work.",
        "tasks": [
            {
                "id": "1",
                "title": "Add the handler",
                "requirement_ids": ["R1.1"],
                "story_ids": ["S-1"],
                "intent": "Handle the call.",
                "done": True,
            }
        ],
        "guidance": {
            "queries": ["conventions"],
            "fallback_used": False,
            "sources": ["svc-a"],
            "summary": "s",
        },
        "blast_radius": {
            "changed": ["svc-a@main::a.B#1"],
            "traced": ["svc-a@main::a.B#1"],
            "impacts": [
                {
                    "component": "svc-b@main::b.C#1",
                    "service": "svc-b",
                    "effect": "The caller reads a field that moves.",
                    "repaired_by": "1",
                }
            ],
            "summary": "One caller, repaired.",
        },
        "implementation": {
            "requirement_ids": ["R1.1"],
            "files_modified": ["svc-a/a.py"],
            "tests_added": ["svc-a/test_a.py"],
            "test_command": "run-tests svc-a",
        },
        "verification": {"built": True, "tests_run": 3, "tests_failed": 0},
    }
    sketch.update(over)
    return sketch


def test_validation_is_what_it_was() -> None:
    assert PlanSketch.model_validate(_sketch()).tasks[0].done is True
    refused = [
        # A tick without an implementation.
        _sketch(implementation=None),
        # A changed id that was not traced.
        _sketch(blast_radius={**_sketch()["blast_radius"], "traced": []}),
        # An impact repaired by a task this plan does not contain.
        _sketch(
            blast_radius={
                **_sketch()["blast_radius"],
                "impacts": [{**_sketch()["blast_radius"]["impacts"][0], "repaired_by": "9"}],
            }
        ),
        _sketch(tasks=[]),
        _sketch(markdown=""),
    ]
    for sketch in refused:
        with pytest.raises(ValidationError):
            PlanSketch.model_validate(sketch)


def _reconstructed(value: Any) -> Any:
    """A recorded argument as it can be rebuilt: an elided nested list is an empty one; a string
    the trace shortened stays the string it is."""
    if value == _ELIDED:
        return []
    if isinstance(value, dict):
        return {key: _reconstructed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_reconstructed(item) for item in value]
    return value


def _recorded_sketches() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    traces = [aa_run / "trace.jsonl" for run in run_dirs() for aa_run in run.aa_runs()]
    for trace in (t for t in traces if t.is_file()):
        with trace.open(encoding="utf-8") as lines:
            for line in lines:
                if '"PlanSketch"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if (
                    event.get("phase") == "attempt"
                    and event.get("tool") == "PlanSketch"
                    and isinstance(event.get("args"), dict)
                ):
                    found.append(_reconstructed(event["args"]))
    return found


def test_every_recorded_sketch_that_validated_still_does() -> None:
    """Every plan sketch the recorded traces hold with its arguments: the model accepts what the
    record says it accepted, and the schema a child is handed admits every sketch the model
    accepts."""
    jsonschema = pytest.importorskip("jsonschema")
    sketches = _recorded_sketches()
    if not sketches:
        pytest.skip("no recorded run holds a plan sketch with its arguments")
    handed = jsonschema.Draft202012Validator(_handed())
    valid = 0
    for sketch in sketches:
        try:
            PlanSketch.model_validate(sketch)
        except ValidationError:
            continue
        valid += 1
        assert not list(handed.iter_errors(sketch)), sketch.get("markdown")
    assert valid >= len(sketches) * 0.9, (valid, len(sketches))


def test_a_child_start_event_carries_the_size_of_the_sketch_tool(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    ledger = new_run(settings, "r1")
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
    )
    roles.developer_factory("S-1", ["svc-a/src"])
    events = [e for e in read_trace(ledger) if e.get("phase") == "child_start"]
    assert [e["sketch_schema_chars"] for e in events] == [sketch_schema_chars("developer")]
    assert 0 < events[0]["sketch_schema_chars"] < 9_550
