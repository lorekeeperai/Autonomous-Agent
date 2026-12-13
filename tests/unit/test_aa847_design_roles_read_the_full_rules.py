"""The output tools of the roles that design state every rule and field description of the records
they nest; a Developer child's plan sketch keeps its short text through subclasses of its own.

The tools Business, the Architect and its segment agents fill in state what counts as a changed
component, what counts as a dependent, that an impact names the story that repairs it ordered
before or with the change, and the rules of the guidance record. Those are instructions a design
role acts on, and a design that follows fewer of them reaches fewer parts of an estate.

The tools still carry no project history in a docstring, no generated title, the root description
once, synthetic examples, and nothing written to a private store of the library
(`tests/unit/test_aa834_output_tools.py` holds all of it).
"""

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Impact,
    RequirementSet,
    TaskPlan,
)
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.nodes.segments import (
    PlanSketch,
    PlanSketchBlastRadius,
    PlanSketchImpact,
    TaskDetails,
    assemble_plan,
    segment_output_models,
)
from autonomous_agent.roles.factory import ROLE_OUTPUT_MODELS
from tests.harness.recorded_runs import run_dirs

#: The blast-radius record as the design roles read it: each sentence an instruction or a
#: definition.
BLAST_RADIUS_GUIDANCE = (
    (
        "Lorekeeper ids of the existing components this artifact changes - routes, methods, classes, "
        "schemas, configuration a running service reads."
    ),
    "Empty means purely additive: nothing that exists is edited.",
    "The ids you ran trace_dependencies on.",
    (
        "Every changed id must appear here (an #arity suffix present on one side only is tolerated); "
        "a changed id that was not traced refuses the whole artifact."
    ),
    (
        "One entry per dependent the change would break, each naming the story or task that repairs "
        "it."
    ),
    "Empty when the trace reached nothing that breaks.",
    "One dependent a change to existing code would break, and the story or task that repairs it.",
    (
        "The Lorekeeper component id of the dependent that would break - a caller, importer or route "
        "consumer that trace_dependencies reached."
    ),
    "Copy it verbatim from the trace output, as for `evidence`.",
    "Empty when the repair is on the changed side - the change reshaped so nothing breaks.",
    (
        "What breaks and how, in one sentence: the signature, response shape, route or behaviour the "
        "dependent relies on, and what the change does to it."
    ),
    (
        "The id of the story (in a design) or task (in a plan) that carries this repair, ordered "
        "before or with the change."
    ),
    (
        "It must be one of this artifact's own ids - an id this artifact does not contain refuses "
        "the whole artifact."
    ),
    (
        "The blast radius for a human, in your own words: what changed, what the trace reached, what "
        "is repaired where - or that the change is purely additive and why."
    ),
)

#: The guidance record's rules, as Business's tool states them (an optional record's description
#: is carried; a design's required one is not): what each branch of `fallback_used` owes.
GUIDANCE_RECORD_RULES = (
    "name the Lorekeeper searches you actually ran",
    "cannot report an empty search and still emit an artifact",
    "Guidance found in Lorekeeper must be attributed",
    "checked against the steering file you were actually given",
    "guidance lives in wiki pages, README files and tickets as often as in components",
    "is allowed and is not a contradiction",
    "relevant but not specific enough to author from",
)

#: Per output tool of a design role, the sentences it must state.
GUIDANCE: dict[str, tuple[str, ...]] = {
    "RequirementSet": (
        *GUIDANCE_RECORD_RULES,
        "the document a human reads and the pipeline saves to the artifacts directory",
        "same content in the shape the downstream gates join on",
        "without it there is no deliverable",
        "without them there are no ids for the design and the tasks to trace to",
        "A run blocked on an irreconcilable conflict in the prompt may legitimately have neither",
        "The record of what you looked at before you kept or excluded a part of the estate",
        "`assumption` keeps the wording of the resolution",
        "Bounds are soft: the gate reports an oversize entry, the schema loads it.",
        "excluded only with the evidence you looked at",
        "each looked up in the estate before it was resolved",
    ),
    "DesignSketch": (
        *BLAST_RADIUS_GUIDANCE,
        "A purely additive design records an empty `changed` and says so in `summary`.",
        "reused: an in-scope surface the design only calls through its existing routes",
        "Two stories that could be built at the same time must not name overlapping paths.",
    ),
    "StoryDetails": (
        (
            "`evidence` is what makes it a citation rather than an assertion: a component id is a "
            "lookup a reader can repeat."
        ),
        "do not paraphrase or shorten it, do not drop the @branch, do not add a parameter list",
        (
            "a cache-key prefix, an error-code family, the constructor of a store one story defines "
            "and others call, an event name, a config key, a module path, a data shape"
        ),
        "Bounds are soft: the gate reports an oversize entry, the schema loads it.",
        "what a consumer copies verbatim",
        "Declare the paths this story creates or edits, not the ones it only reads.",
    ),
    "Design": (
        *BLAST_RADIUS_GUIDANCE,
        "ordering is real information the task plan is expected to honour",
        "which stories rest on which is part of the design",
        (
            "`evidence` is what makes it a citation rather than an assertion: a component id is a "
            "lookup a reader can repeat."
        ),
        "the constructor of a store one story defines and others call",
        "Bounds are soft: the gate reports an oversize entry, the schema loads it.",
    ),
    "DescriptionRewrite": ("One story description, rewritten to fit its cap.",),
    "StoryFieldsRewrite": ("only the fields asked for",),
    # The answer of the one look at a finished design.
    "ReachAnswer": ("only what is added", "Never a story the design already has."),
    # The answer of the one ask after the scope rounds.
    "ScopeFollowup": ("only what is added", "Never a story the sketch already has."),
    "ResearchDigest": ("a renamed field breaks it",),
}

#: The largest each design role's tool may be: the size of the same rules carried with
#: generated titles and a second copy of the root's description.
BEFORE_THE_SHORTENING = {
    "RequirementSet": 7_367,
    "DesignSketch": 8_348,
    "StoryDetails": 9_105,
    "Design": 13_884,
    "DescriptionRewrite": 817,
    "StoryFieldsRewrite": 2_095,
    # With the caller of an entry point and the identifiers a story assumed.
    "ReachAnswer": 7_949,
    "ScopeFollowup": 3_050,
    "ResearchDigest": 4_412,
}


def _spec(model: type[BaseModel]) -> dict[str, Any]:
    return dict(StructuredOutputTool(model).tool_spec)


def _text(model: type[BaseModel]) -> str:
    """A tool's text as one line: a docstring's line breaks are in the description as written."""
    return " ".join(json.dumps(_spec(model), ensure_ascii=False).replace("\\n", " ").split())


def design_role_tools() -> dict[str, type[BaseModel]]:
    """Every output tool of a role that designs: Business, the Architect and its segment agents
    (the rewrites of a refused answer among them), a researcher."""
    models: list[type[BaseModel]] = [ResearchDigest]
    for role in ("business", "architect_design"):
        models += [ROLE_OUTPUT_MODELS[role], *segment_output_models(role)]
    return {model.__name__: model for model in models}


def test_every_design_role_tool_states_the_rules_it_stated() -> None:
    tools = design_role_tools()
    assert set(tools) == set(GUIDANCE)
    for name, sentences in GUIDANCE.items():
        text = _text(tools[name])
        for sentence in sentences:
            assert sentence in text, (name, sentence)
        size = len(json.dumps(_spec(tools[name])))
        assert size <= BEFORE_THE_SHORTENING[name], (name, size)


def test_no_design_role_tool_carries_project_history_or_a_title() -> None:
    for name, model in design_role_tools().items():
        text = _text(model)
        for history in ("2026", "AA-", "Since ", "no longer", "Until this day", '"title": "'):
            assert history not in text, (name, history)


def _structure(node: Any, *, properties: bool = False) -> Any:
    """A schema without its text - what a validator reads. A property may itself be named
    `description`, so the keys of a `properties` mapping are kept."""
    if isinstance(node, dict):
        return {
            key: _structure(value, properties=key == "properties")
            for key, value in node.items()
            if properties or key not in ("description", "examples", "title")
        }
    if isinstance(node, list):
        return [_structure(value) for value in node]
    return node


def test_a_child_plan_sketch_keeps_its_short_text_through_its_own_subclasses() -> None:
    fields = PlanSketch.model_fields
    assert fields["blast_radius"].annotation is PlanSketchBlastRadius
    assert fields["guidance"].annotation is GuidanceRecord
    # The subclasses change text and nothing else: the same fields, the same types, the same
    # bounds - so the same schema once the text is taken out.
    for short, full in (
        (PlanSketchImpact, Impact),
        (PlanSketchBlastRadius, BlastRadius),
    ):
        assert issubclass(short, full)
        assert list(short.model_fields) == list(full.model_fields)
        for name, field in full.model_fields.items():
            twin = short.model_fields[name]
            assert twin.is_required() == field.is_required(), (short.__name__, name)
            assert twin.metadata == field.metadata, (short.__name__, name)
        as_full = json.loads(
            json.dumps(_structure(short.model_json_schema())).replace(short.__name__, full.__name__)
        )
        as_full = json.loads(json.dumps(as_full).replace("PlanSketchImpact", "Impact"))
        assert as_full == _structure(full.model_json_schema()), short.__name__
    # The tool a child's first request carries holds none of the long sentences; the rules its
    # validators apply are in it.
    spec = _spec(PlanSketch)
    # The ceiling admits the guidance record's field descriptions and the
    # descriptions of the guidance and verification fields.
    assert len(json.dumps(spec)) <= 9_550, len(json.dumps(spec))
    text = _text(PlanSketch)
    for sentence in (BLAST_RADIUS_GUIDANCE[0], BLAST_RADIUS_GUIDANCE[7], *GUIDANCE_RECORD_RULES):
        assert sentence not in text, sentence
    for rule in (
        "Every changed id must be here",
        "An id this artifact does not contain refuses the whole artifact",
    ):
        assert rule in text, rule
    assert len(json.dumps(_spec(TaskDetails))) <= 1_250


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
                    "files": None,
                    "effect": "The caller reads a field that moves.",
                    "repaired_by": "1",
                }
            ],
            "summary": "One caller, repaired.",
        },
    }
    sketch.update(over)
    return sketch


def test_a_child_sketch_validates_dumps_and_feeds_its_plan_as_before() -> None:
    sketch = PlanSketch.model_validate(_sketch())
    # The data a sketch dumps is the shared models' data, field for field.
    radius = BlastRadius.model_validate(_sketch()["blast_radius"])
    guidance = GuidanceRecord.model_validate(_sketch()["guidance"])
    assert sketch.blast_radius.model_dump() == radius.model_dump()
    assert sketch.guidance.model_dump() == guidance.model_dump()
    assert sketch.blast_radius.impacts[0].files == []
    # A record built from the shared models loads into a sketch.
    built = PlanSketch.model_validate(
        {
            "markdown": "Order of work.",
            "tasks": sketch.tasks,
            "guidance": guidance,
            "blast_radius": radius,
        }
    )
    assert built.model_dump() == sketch.model_dump()
    # The refusals are the shared models' own.
    for refused in (
        _sketch(blast_radius={**_sketch()["blast_radius"], "traced": []}),
        _sketch(
            blast_radius={
                **_sketch()["blast_radius"],
                "impacts": [{**_sketch()["blast_radius"]["impacts"][0], "repaired_by": "9"}],
            }
        ),
        _sketch(guidance={**_sketch()["guidance"], "sources": []}),
        _sketch(guidance={"queries": [], "fallback_used": True, "summary": "s"}),
        _sketch(blast_radius={**_sketch()["blast_radius"], "summary": ""}),
    ):
        with pytest.raises(ValidationError):
            PlanSketch.model_validate(refused)
    # The plan a sketch feeds holds the shared records themselves - the type every reader of a
    # plan compares, merges and renders - and loads again from its own dump.
    details = TaskDetails.model_validate(
        {
            "tasks": [
                {
                    "id": "1",
                    "title": "Add the handler",
                    "requirement_ids": ["R1.1"],
                    "story_ids": ["S-1"],
                }
            ]
        }
    )
    plan = assemble_plan(sketch, [details.tasks])
    assert type(plan.blast_radius) is BlastRadius
    assert [type(impact) for impact in plan.blast_radius.impacts] == [Impact]
    assert type(plan.guidance) is GuidanceRecord
    assert plan.blast_radius == radius and plan.guidance == guidance
    again = TaskPlan.model_validate_json(plan.model_dump_json())
    assert again.model_dump() == plan.model_dump()
    assert again.blast_radius == plan.blast_radius and again.guidance == plan.guidance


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
    ("name", "model"), [("requirements.json", RequirementSet), ("design.json", Design)]
)
def test_every_recorded_artifact_validates_as_it_did(name: str, model: type[BaseModel]) -> None:
    """Every recorded artifact of a design role: the model loads it to the data it holds (a text
    is not a rule - what was accepted is accepted, to the same record), and its dump loads to the
    same record again."""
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
        # Every key the artifact recorded is in the record as it was written.
        for key in ("guidance", "blast_radius"):
            if artifact.get(key) is not None:
                assert {k: v for k, v in dumped[key].items() if k in artifact[key]} == {
                    k: v for k, v in artifact[key].items() if v is not None
                } | {k: dumped[key][k] for k, v in artifact[key].items() if v is None}
    assert accepted, name
