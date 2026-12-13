"""Every constraint the requirements document states about an artifact, as a schema rule.

A violation is a validation error at the moment the model emits the artifact, not something a later
stage has to notice: each role runs exactly once, so a rule this file does not encode is a rule
nothing enforces.

Two rules earn most of the tests below because both are unfalsifiable from prose alone:

- **`GuidanceRecord`** — "search Lorekeeper for the organisation's own authoring guidance; if you
  find nothing specific, use the checked-in steering file". A role can simply not search and write
  the document anyway, so the report is a required field with `queries` at `min_length=1` and a
  branch-dependent obligation on each side of `fallback_used`.
- **`TaskPlan.implemented`** — recomputed from the attached `Implementation`, never trusted from the
  model: the boolean is advisory and the artifact is the claim that can be checked.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from autonomous_agent.contracts import (
    COMPONENT_ID_RE,
    BlastRadius,
    Design,
    Deviation,
    GuidanceRecord,
    Impact,
    Implementation,
    IntegrationPoint,
    IntegrationReport,
    RepositoryResult,
    Requirement,
    RequirementSet,
    ScopeTerm,
    SharedConvention,
    Task,
    TaskPlan,
    Unfinished,
    UserStory,
    Verification,
    evidence_findings,
    id_covered,
    resolve_requirement_id,
)

STEERING = "autonomous_agent/guidance/steering/product-requirements-guidelines.md"


def _guidance(**kw: Any) -> GuidanceRecord:
    base: dict[str, Any] = {
        "queries": ["requirement templates", "acceptance criteria notation"],
        "sources": ["standards@main::docs.requirements"],
        "fallback_used": False,
        "fallback_file": None,
        "summary": "the house template requires EARS acceptance criteria",
    }
    base.update(kw)
    return GuidanceRecord(**base)


#: One real-shaped Lorekeeper id, reused by the blast-radius fixtures below so the ids read like the
#: ones the roles copy out of `trace_dependencies`.
ORDER_LOOKUP = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"


def _blast_radius(**kw: Any) -> BlastRadius:
    """A purely additive record unless told otherwise: the shape every fixture in this file can carry
    without naming a story or task, because nothing existing is changed."""
    base: dict[str, Any] = {
        "changed": [],
        "traced": [],
        "impacts": [],
        "summary": "purely additive: no existing component is changed",
    }
    base.update(kw)
    return BlastRadius(**base)


def _impact(**kw: Any) -> Impact:
    base: dict[str, Any] = {
        "component": ORDER_LOOKUP,
        "service": "ts-order-service",
        "files": ["ts-order-service/src/main/java/order/service/OrderServiceImpl.java"],
        "effect": "the response drops `orderStatus`, which this caller reads to decide refundability",
        "repaired_by": "S-1",
    }
    base.update(kw)
    return Impact(**base)


def _story(**kw: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R-1"],
        "title": "Add reach endpoint",
        "description": "Expose a new read-only endpoint.",
        "depends_on": [],
        "integration_points": [
            IntegrationPoint(
                service="reporting",
                api="GET /v1/reach",
                direction="pull",
                evidence="reporting@main::app.routes.reach",
            )
        ],
        "test_plan": ["returns 200 for a known campaign"],
        "measurable_done": "p95 under 400ms on the fixture corpus",
    }
    base.update(kw)
    return UserStory(**base)


def _requirement(**kw: Any) -> Requirement:
    base: dict[str, Any] = {
        "id": "R-1",
        "statement": "Surface cross-company reach",
        "input": "campaign id",
        "logic": "join the three reach tables",
        "measurable_output": "deduplicated reach count",
        "acceptance_criteria": ["a known campaign returns a non-zero count"],
        "existing_surfaces": ["reporting@main::app.routes.reach"],
        "assumption": None,
    }
    base.update(kw)
    return Requirement(**base)


def _task(**kw: Any) -> Task:
    base: dict[str, Any] = {
        "id": "T1",
        "title": "Add the endpoint",
        "requirement_ids": ["R-1"],
        "story_ids": ["S-1"],
        "steps": ["add the route", "wire the handler"],
    }
    base.update(kw)
    return Task(**base)


def _implementation(**kw: Any) -> Implementation:
    base: dict[str, Any] = {
        "requirement_ids": ["R-1"],
        "files_added": ["src/reach.py"],
        "files_modified": [],
        "tests_added": ["tests/test_reach.py"],
        "test_command": "pytest -q",
    }
    base.update(kw)
    return Implementation(**base)


# --- GuidanceRecord: the schema half of "search Lorekeeper first" ------------------------------


def test_a_guidance_record_must_name_at_least_one_search() -> None:
    """`queries` is `min_length=1` because "I searched" is otherwise a claim with no content.

    A role that reports an empty search and still emits an artifact has discharged nothing of the
    customer's requirement, and `guidance_findings` cannot check a list that is allowed to be empty.
    """
    with pytest.raises(ValidationError):
        _guidance(queries=[])


def test_a_fallback_claim_must_name_the_file_it_fell_back_to() -> None:
    """Half the requirement is the fallback, so the fallback has to be attributable.

    `grounding.guidance.guidance_findings` then checks the named file against the steering file the
    role was actually given — a check that has nothing to compare against if the field may be blank.
    """
    with pytest.raises(ValidationError, match="`fallback_file` of the guidance record is required"):
        _guidance(fallback_used=True, fallback_file=None, sources=[])


def test_guidance_claimed_from_lorekeeper_must_be_cited() -> None:
    """The one claim this record exists to stop: organisational guidance nobody can find again.

    `sources` is free text rather than a component id on purpose — guidance lives in Confluence pages,
    README files and tickets as often as in components, and demanding a component id would push a role
    towards the fallback whenever the real guidance was a wiki page.
    """
    with pytest.raises(
        ValidationError,
        match="`sources` of the guidance record must name where the guidance came from",
    ):
        _guidance(fallback_used=False, sources=[])


def test_a_fallback_may_still_cite_what_it_found() -> None:
    """Not a contradiction, and deliberately allowed.

    A role may find something relevant but not specific enough to author from. Saying so is more
    honest than hiding either half, and a schema that forbade it would teach the model to drop one.
    """
    record = _guidance(fallback_used=True, fallback_file=STEERING, sources=["wiki::Standards"])
    assert record.fallback_used is True
    assert record.sources == ["wiki::Standards"]


# --- RequirementSet ----------------------------------------------------------------------------


def test_blocked_requirement_set_requires_a_reason() -> None:
    with pytest.raises(ValidationError, match="blocked_reason"):
        RequirementSet(status="blocked", blocked_reason=None, requirements=[])


def test_a_blocked_requirement_set_needs_nothing_but_a_reason() -> None:
    """A run blocked on an irreconcilable conflict never wrote a document or ran a search.

    So `markdown` and `guidance` are optional *fields* and mandatory only for `validated` — the same
    shape `blocked_reason` has, from the other side. Requiring them of a blocked set would
    make the honest outcome unexpressible and invite a fabricated one.
    """
    blocked = RequirementSet(
        status="blocked", blocked_reason="the prompt asks for two incompatible outputs"
    )
    assert blocked.markdown == ""
    assert blocked.guidance is None
    assert blocked.requirements == []


def test_validated_requirement_set_needs_requirements() -> None:
    """Without ids there is nothing for the design and the tasks to trace to."""
    with pytest.raises(ValidationError, match="at least one requirement"):
        RequirementSet(status="validated", requirements=[], markdown="# r", guidance=_guidance())


def test_validated_requirement_set_needs_the_requirements_markdown() -> None:
    """`requirements.md` is the customer's deliverable, so a validated set without it is not one.

    Checked with `.strip()`, so whitespace does not satisfy it: a file of blank lines in the artifacts
    directory reads as a lost deliverable rather than as a missing one.
    """
    with pytest.raises(ValidationError, match="requirements.md markdown"):
        RequirementSet(
            status="validated",
            requirements=[_requirement()],
            markdown="   \n\t",
            guidance=_guidance(),
        )


def test_validated_requirement_set_must_record_its_guidance() -> None:
    """The field is required for a validated set, which is what makes the search unavoidable."""
    with pytest.raises(ValidationError, match="record the guidance"):
        RequirementSet(status="validated", requirements=[_requirement()], markdown="# r")


def test_a_validated_requirement_set_carries_both_views_of_the_same_content() -> None:
    """`markdown` is what a human reads; `requirements` is what the downstream gates join on."""
    validated = RequirementSet(
        status="validated",
        requirements=[_requirement()],
        markdown="# Requirements\n",
        guidance=_guidance(),
    )
    assert validated.markdown.startswith("# Requirements")
    assert [r.id for r in validated.requirements] == ["R-1"]


def test_requirement_carries_input_logic_and_measurable_output() -> None:
    assert _requirement().measurable_output == "deduplicated reach count"


# --- the design's stories and their evidence ---------------------------------------------------


def test_story_must_trace_to_a_requirement() -> None:
    with pytest.raises(ValidationError):
        _story(requirement_ids=[])


def test_story_must_have_a_test_plan() -> None:
    with pytest.raises(ValidationError):
        _story(test_plan=[])


def test_integration_point_direction_is_pull_or_push() -> None:
    with pytest.raises(ValidationError):
        # the wrong literal is the point of the test, so the type error is expected
        IntegrationPoint(service="s", api="a", direction="sideways", evidence="s@main::x")  # type: ignore[arg-type]


def test_malformed_evidence_validates_and_is_a_finding() -> None:
    """The evidence format rule reports, it does not refuse.

    Free-text evidence is an assertion rather than a lookup a reader can repeat, so it is
    named — by `evidence_findings`, as `"<story id> / <service> <api>: <evidence!r>"`, one line per
    offending point in story order, which `design_gate` records and `status.md` renders. A refusal
    would cost a whole second `Design` generation over one citation's format, and the invariant says
    provenance reports while traceability halts. A design whose only defect is prose evidence validates.
    """
    prose = "SeatServiceImpl.getLeftTicketOfInterval in ts-seat-service"
    point = IntegrationPoint(
        service="ts-seat-service", api="GET /seats", direction="pull", evidence=prose
    )
    assert point.evidence == prose, "kept verbatim: the finding quotes what was written"

    design = Design(
        markdown="# design",
        stories=[
            _story(id="S-1"),
            _story(id="S-2", integration_points=[_story().integration_points[0], point]),
        ],
        guidance=_guidance(),
        blast_radius=_blast_radius(),
    )
    assert evidence_findings(design) == [f"S-2 / ts-seat-service GET /seats: {prose!r}"]

    clean = Design(
        markdown="# design", stories=[_story()], guidance=_guidance(), blast_radius=_blast_radius()
    )
    assert evidence_findings(clean) == []


def test_evidence_accepts_the_arity_discriminator() -> None:
    ip = IntegrationPoint(
        service="s", api="a", direction="pull", evidence="repo@main::mod.fn#2:ab12cd"
    )
    assert ip.evidence.endswith("#2:ab12cd")


#: The eight ways an architect might cite one method, and the verdict `evidence_findings` gives each.
#: Two pass and six fail: five
#: of the six failures are a *reasonable* citation of a real component (a missing `@branch`, a bare
#: qualified name, a Java parameter list, `#` used as a member separator, prose), and the sixth is the
#: `api` field's value put in the wrong field. `False` is a finding in `status.md`, not a refusal.
MEASURED_EVIDENCE_VERDICTS: list[tuple[str, bool]] = [
    ("ts-seat-service@master::seat.service.SeatServiceImpl.getDirectProportion#1:0a026b", True),
    ("ts-seat-service@master::seat.service.SeatServiceImpl.getDirectProportion", True),
    # no `@branch` on the space id
    ("ts-seat-service::seat.service.SeatServiceImpl.getDirectProportion", False),
    # no space id at all
    ("seat.service.SeatServiceImpl.getDirectProportion", False),
    # a parameter list, as a Java signature would carry
    ("ts-seat-service@master::seat.service.SeatServiceImpl.getDirectProportion(String)", False),
    # `#` as a member separator rather than an arity discriminator, and the package dropped
    ("ts-seat-service@master::SeatServiceImpl#getDirectProportion", False),
    # prose naming the same method
    ("SeatServiceImpl.getDirectProportion in ts-seat-service", False),
    # the route, which belongs in `api`
    ("GET /api/v1/configservice/configs/{name}", False),
]


@pytest.mark.parametrize(("evidence", "accepted"), MEASURED_EVIDENCE_VERDICTS)
def test_which_of_the_eight_measured_citations_of_one_method_is_a_finding(
    evidence: str, accepted: bool
) -> None:
    """All eight validate; the six the regex rejects are findings; the rows stay pinned as data.

    The rule has one spelling, `COMPONENT_ID_RE`; a `False` verdict costs one line in
    `status.md`. Pinned as *data* so a change to the regex has to state which of these eight it
    means to move.
    """
    point = IntegrationPoint(service="s", api="a", direction="pull", evidence=evidence)
    assert point.evidence == evidence
    design = Design(
        markdown="# design",
        stories=[_story(integration_points=[point])],
        guidance=_guidance(),
        blast_radius=_blast_radius(),
    )
    assert evidence_findings(design) == ([] if accepted else [f"S-1 / s a: {evidence!r}"])


def test_the_evidence_format_is_stated_in_the_schema_the_architect_is_handed() -> None:
    """The evidence format is stated where the model reads it, in the one field that has a format.

    Pydantic emits no custom `field_validator` into `model_json_schema()`, and that schema *is* the
    forced-output tool definition the architect fills — so without a description `evidence` would
    cross to the model as `{"title": "Evidence", "type": "string"}`.
    `evidence` is the only field with a format in any of the three artifact schemas.

    Asserted on content rather than on presence, for the same reason as the `did_not_finish` test
    below: a description that named the field without stating the shape would satisfy the weaker check
    while closing nothing.
    """
    field = IntegrationPoint.model_json_schema()["properties"]["evidence"]

    description = field.get("description", "")
    assert "::" in description, "the separator is the shape, so the shape has to appear"
    assert "branch" in description, "a dropped @branch is a measured failure, so name the branch"
    assert (
        "verbatim" in description
    ), "the instruction that matters is copy, not compose — five of the six failures are paraphrases"
    assert "get_component" in description, "say which tool output to copy it out of"
    assert (
        "status.md" in description
    ), "since 21/09/2026 the consequence of a malformed id is a report, and the schema says where"

    # At least one example, and every example is an id the validator actually accepts: an example that
    # failed the rule it illustrates would be worse than none.
    examples = field.get("examples", [])
    assert examples, "an example is the cheapest statement of a format"
    for example in examples:
        assert COMPONENT_ID_RE.match(example), f"the example {example!r} fails its own field's rule"

    assert field.get("pattern"), "the machine-checkable half of the rule reaches the schema too"


def test_the_schema_pattern_and_the_validator_are_the_same_regex_and_cannot_drift() -> None:
    """One `COMPONENT_ID_RE` object, read twice, so the rule has exactly one spelling.

    The schema's `pattern` is `COMPONENT_ID_RE.pattern` rather than a copy of the regex source,
    because a second spelling is a second rule the moment anyone edits one of them — and this one
    would drift *silently*: the schema telling the model to send what the report then flags.
    This test is the thing that fails instead.

    The schema's `pattern` and the
    regex `evidence_findings` classifies with are the **same object** — `is`, not `==` — and the
    pattern rebuilt from the schema alone agrees with the classifier on all eight citations.
    """
    field = IntegrationPoint.model_json_schema()["properties"]["evidence"]
    assert field["pattern"] is COMPONENT_ID_RE.pattern

    from_schema = re.compile(field["pattern"])
    for evidence, accepted in MEASURED_EVIDENCE_VERDICTS:
        point = IntegrationPoint(service="s", api="a", direction="pull", evidence=evidence)
        design = Design(
            markdown="# design",
            stories=[_story(integration_points=[point])],
            guidance=_guidance(),
            blast_radius=_blast_radius(),
        )
        assert (from_schema.match(evidence) is not None) is accepted, evidence
        assert (evidence_findings(design) == []) is accepted, evidence


def test_nothing_refuses_a_malformed_evidence_and_field_pattern_is_still_not_used() -> None:
    """`json_schema_extra` documents; nothing validates.

    `Field(pattern=...)` is not used: it would *be* a refusal, costing a second
    generation of the artifact. So a malformed evidence validates — which proves that neither the
    validator nor a core constraint refuses it — the field carries no constraint metadata, and the
    schema carries the pattern the model reads.
    """
    point = IntegrationPoint(service="s", api="a", direction="pull", evidence="app.routes.reach")
    assert point.evidence == "app.routes.reach"
    assert not IntegrationPoint.model_fields["evidence"].metadata, "no core constraint on the field"
    field = IntegrationPoint.model_json_schema()["properties"]["evidence"]
    assert field["pattern"] == COMPONENT_ID_RE.pattern, "documented for the model, enforced nowhere"


def test_the_documented_field_did_not_change_what_a_story_can_be_built_from() -> None:
    """A `description`, `examples` and a `json_schema_extra` are documentation:
    `evidence` is a plain required `str` and every caller of `_story()` constructs."""
    story = _story()
    assert story.integration_points[0].evidence == "reporting@main::app.routes.reach"
    assert Design(
        markdown="# design", stories=[story], guidance=_guidance(), blast_radius=_blast_radius()
    ).stories == [story]

    schema = IntegrationPoint.model_json_schema()
    assert schema["properties"]["evidence"]["type"] == "string"
    assert "evidence" in schema["required"]
    with pytest.raises(ValidationError):
        IntegrationPoint(service="s", api="a", direction="pull")  # type: ignore[call-arg]


def test_a_design_needs_its_markdown_its_stories_and_its_guidance() -> None:
    """All three are required, and each closes a different hole.

    Without `markdown` there is no `design.md` to save to the artifacts directory; without `stories`
    the Developer has nothing to trace a task to; without `guidance` the architect's grounding is
    unrecorded, which is the field the whole search-Lorekeeper-first requirement rests on.
    """
    design = Design(
        markdown="# design", stories=[_story()], guidance=_guidance(), blast_radius=_blast_radius()
    )
    assert design.stories[0].id == "S-1"

    with pytest.raises(ValidationError):
        Design(markdown="", stories=[_story()], guidance=_guidance(), blast_radius=_blast_radius())
    with pytest.raises(ValidationError):
        Design(markdown="# design", stories=[], guidance=_guidance(), blast_radius=_blast_radius())
    with pytest.raises(ValidationError):
        Design(markdown="# design", stories=[_story()], blast_radius=_blast_radius())  # type: ignore[call-arg]


# --- BlastRadius: the schema half of "establish the blast radius before changing existing code" ----
#
# The third layer of the guidance precedent: the prompt carries the instruction, this record makes it
# mandatory, the gate writes it to the trace. A dangling id *inside* one artifact - a changed component
# that was not traced, an impact no story or task repairs - is the same shape as a story citing an
# unknown requirement and is refused here; a gap *between* artifacts is provenance and is reported by
# the gates instead.


def test_a_design_requires_a_blast_radius_record() -> None:
    """Required, like `guidance`, and for the same reason: a step a role can skip and still emit its
    artifact is aspirational. `is_required()` is asserted as well as the refusal, because a default
    would make the forced-output schema advertise the field as optional."""
    assert Design.model_fields["blast_radius"].is_required()
    with pytest.raises(ValidationError, match="blast_radius"):
        Design(markdown="# design", stories=[_story()], guidance=_guidance())  # type: ignore[call-arg]


def test_a_task_plan_requires_a_blast_radius_record() -> None:
    assert TaskPlan.model_fields["blast_radius"].is_required()
    with pytest.raises(ValidationError, match="blast_radius"):
        TaskPlan(markdown="# Tasks", tasks=[_task()], guidance=_guidance())  # type: ignore[call-arg]


def test_a_purely_additive_blast_radius_is_valid() -> None:
    """Empty `changed`, `traced` and `impacts` is the honest record of a change that edits nothing
    that exists - and it still owes the summary, which is the one thing a reader gets."""
    record = BlastRadius(summary="purely additive: no existing component is changed")
    assert (record.changed, record.traced, record.impacts) == ([], [], [])
    design = Design(
        markdown="# design", stories=[_story()], guidance=_guidance(), blast_radius=record
    )
    assert design.blast_radius == record
    with pytest.raises(ValidationError):
        BlastRadius(summary="")


def test_a_changed_component_that_was_not_traced_is_refused() -> None:
    """The rule the record exists for: a role that says it changed a component must say it traced it.
    The message names the id, so the re-emission knows what to trace."""
    other = "ts-order-service@master::order.service.OrderServiceImpl.queryOrders#2:aa10b2"
    with pytest.raises(ValidationError) as refused:
        _blast_radius(changed=[ORDER_LOOKUP], traced=[other])
    message = str(refused.value)
    assert ORDER_LOOKUP in message and "not traced" in message
    assert other not in message, "only the untraced id is named"

    traced = _blast_radius(changed=[ORDER_LOOKUP], traced=[ORDER_LOOKUP])
    assert traced.changed == [ORDER_LOOKUP]


def test_id_covered_is_lenient_about_the_arity_suffix() -> None:
    """Equal, or one a prefix of the other, both sides stripped - so an `#arity:hash` suffix copied
    from one tool's output and not another's does not refuse a paid artifact. The prefix rule's false
    positive is pinned as data rather than hidden: `a::B.c` reads as covering the sibling `a::B.cd`,
    and `id_covered`'s docstring says why that is accepted."""
    assert id_covered("a::B.c", ["a::B.c#2:90dc49"])
    assert id_covered("a::B.c#2:90dc49", ["a::B.c"])
    assert id_covered("a::B.c", ["a::B.c"])
    assert id_covered("  a::B.c ", ["x::Y.z", "a::B.c\n"]), "stripped, and any traced id will do"

    assert not id_covered("a::B.d", ["a::B.c"])
    assert not id_covered("a::C.c", ["a::B.c"])
    assert not id_covered("a::B.c", [])
    assert not id_covered("", ["a::B.c"]) and not id_covered("a::B.c", [""]), "blank covers nothing"

    assert id_covered("a::B.cd", ["a::B.c"]), "the documented false positive of the prefix rule"


def test_a_design_impact_must_be_repaired_by_one_of_its_stories() -> None:
    """A dependent the change would break is carried as a story *of this design*; an impact pointing
    at a story that does not exist is the dangling citation the schema refuses, named in the message.
    """
    with pytest.raises(ValidationError) as refused:
        Design(
            markdown="# design",
            stories=[_story()],
            guidance=_guidance(),
            blast_radius=_blast_radius(
                changed=[ORDER_LOOKUP],
                traced=[ORDER_LOOKUP],
                impacts=[_impact(repaired_by="S-9")],
                summary="the order lookup changes shape",
            ),
        )
    assert "S-9" in str(refused.value) and "S-1" in str(refused.value)

    repaired = Design(
        markdown="# design",
        stories=[_story()],
        guidance=_guidance(),
        blast_radius=_blast_radius(
            changed=[ORDER_LOOKUP],
            traced=[ORDER_LOOKUP],
            impacts=[_impact(repaired_by="S-1")],
            summary="the order lookup changes shape; S-1 carries the caller's repair",
        ),
    )
    assert repaired.blast_radius.impacts[0].repaired_by == "S-1"


def test_a_plan_impact_must_be_repaired_by_one_of_its_tasks() -> None:
    with pytest.raises(ValidationError) as refused:
        TaskPlan(
            markdown="# Tasks",
            tasks=[_task()],
            guidance=_guidance(),
            blast_radius=_blast_radius(impacts=[_impact(repaired_by="T9")], summary="s"),
        )
    assert "T9" in str(refused.value) and "T1" in str(refused.value)

    repaired = TaskPlan(
        markdown="# Tasks",
        tasks=[_task()],
        guidance=_guidance(),
        blast_radius=_blast_radius(impacts=[_impact(repaired_by="T1")], summary="s"),
    )
    assert repaired.blast_radius.impacts[0].repaired_by == "T1"


def test_an_impact_owes_its_effect_and_its_repair() -> None:
    """`effect` and `repaired_by` are `min_length=1`: an impact that says nothing about what breaks or
    who fixes it is the record's whole point left blank."""
    for blank in ({"effect": ""}, {"repaired_by": ""}):
        with pytest.raises(ValidationError):
            _impact(**blank)


def test_null_is_read_as_empty_on_the_blast_radius_lists() -> None:
    """The three list fields of the record, and `Impact.files`, take `None` as `[]` - the same
    coercion every optional list here carries, for the reason `absent_list_is_empty` gives: Strands
    advertises them as nullable. The parametrised test below drives the same four through
    `OPTIONAL_LIST_FIELDS`; this one states the claim in the record's own terms."""
    record = BlastRadius(changed=None, traced=None, impacts=None, summary="additive")
    assert (record.changed, record.traced, record.impacts) == ([], [], [])
    assert _impact(files=None).files == []


# --- Implementation ----------------------------------------------------------------------------


def test_implementation_reports_added_and_modified_files_apart() -> None:
    """A report that cannot say "I changed this" has to call an edit an addition.

    `nodes.workspace.path_findings` checks the two claims against git in **opposite**
    directions — an added path must not have existed, a modified one must actually differ — so they
    cannot share a field.
    """
    impl = _implementation(
        files_added=["src/NewThing.java"], files_modified=["src/StationServiceImpl.java"]
    )
    assert impl.files_added == ["src/NewThing.java"]
    assert impl.files_modified == ["src/StationServiceImpl.java"]


def test_a_change_that_only_edits_existing_files_is_expressible() -> None:
    """`files_added` has no minimum length, so "I only edited existing code" is sayable — a developer
    need not list a file it had not created to satisfy the schema."""
    impl = _implementation(files_added=[], files_modified=["src/StationServiceImpl.java"])
    assert impl.files_added == []


def test_an_added_only_change_needs_no_modified_files() -> None:
    assert _implementation(files_modified=[]).files_modified == []


def test_an_implementation_still_needs_a_test() -> None:
    """Every implemented task is covered by a test, whatever `files_added` holds."""
    with pytest.raises(ValidationError):
        _implementation(tests_added=[])


def test_an_implementation_no_longer_carries_a_story_id() -> None:
    """There is one Developer per run rather than one per story, so the implementation is the run's.

    A caller passing `story_id` gets a silently-ignored extra field on a permissive model;
    `requirement_ids` is what the implementation traces through.
    """
    assert "story_id" not in Implementation.model_fields
    assert "requirement_ids" in Implementation.model_fields


# --- Task and TaskPlan -------------------------------------------------------------------------


def test_a_task_must_cite_at_least_one_requirement() -> None:
    """ "Each task should reference the specific requirement it refers to" is the customer's rule.

    It is `min_length=1` rather than a check in `task_gate` because a task that cites nothing breaks
    the chain requirement -> task -> test at the one point no later stage can repair — and with each
    role running once there is no later stage at all.
    """
    with pytest.raises(ValidationError):
        _task(requirement_ids=[])


def test_a_title_only_task_loads() -> None:
    """`steps` is optional: a task is a one-line checklist entry,
    so a title and a requirement id are a task, and a recorded plan whose task carries no steps loads.
    `None` loads as `[]` because Strands advertises an optional list as nullable. The cap on the
    number of steps lives on `authoring.AuthoredTask`, the detail call's output model, not here."""
    assert _task(steps=[]).steps == []
    assert _task(steps=None).steps == []
    assert _task(steps=["add the route"] * 14).steps == ["add the route"] * 14


def test_a_task_may_serve_no_particular_story() -> None:
    """`story_ids` is optional on purpose — a task may be plumbing that serves several, or none."""
    assert _task(story_ids=[]).story_ids == []


def test_the_implemented_flag_is_recomputed_from_the_attached_implementation() -> None:
    """The model's own boolean is advisory; the artifact it attached is the claim that can be checked.

    Asserted with
    `implemented=True` on input and no implementation, because that is the direction that would
    otherwise reach `status.md` as a run that "completed" nothing.
    """
    plan = TaskPlan(
        markdown="# Tasks\n\n- [ ] T1",
        tasks=[_task(done=False)],
        guidance=_guidance(),
        blast_radius=_blast_radius(),
        implemented=True,
        implementation=None,
    )
    assert plan.implemented is False, "recomputed from `implementation`, never trusted from input"

    implemented = TaskPlan(
        markdown="# Tasks\n\n- [x] T1",
        tasks=[_task(done=True)],
        guidance=_guidance(),
        blast_radius=_blast_radius(),
        implemented=False,
        implementation=_implementation(),
    )
    assert implemented.implemented is True, "and recomputed in the other direction too"


def test_a_ticked_task_with_no_implementation_is_refused() -> None:
    """A plan-only run that ticked its own boxes would be claiming work nobody did.

    That is the failure this pipeline treats as worse than doing nothing, and it is cheap for a model
    to commit: `implement_code` is off by default, so the ordinary run is exactly the one where a
    ticked checkbox is a lie.
    """
    with pytest.raises(ValidationError, match="marked done but no implementation"):
        TaskPlan(
            markdown="# Tasks\n\n- [x] T1",
            tasks=[_task(done=True)],
            guidance=_guidance(),
            blast_radius=_blast_radius(),
        )


def test_an_implementation_with_no_ticked_task_is_refused() -> None:
    """The other direction, and not symmetry for its own sake.

    `status.md`'s traceability matrix reads `done` off `task_gate`'s trace event, so an implementation
    attached to a plan whose every box is unticked produces a report saying nothing was completed
    beside a workspace full of code. Mark what the implementation actually finished.
    """
    with pytest.raises(ValidationError, match="no task is marked done"):
        TaskPlan(
            markdown="# Tasks\n\n- [ ] T1",
            tasks=[_task(done=False)],
            guidance=_guidance(),
            blast_radius=_blast_radius(),
            implementation=_implementation(),
        )


def test_a_task_plan_needs_its_markdown_its_tasks_and_its_guidance() -> None:
    """`tasks.md` is the deliverable of the default run, so a plan without it is not a plan."""
    with pytest.raises(ValidationError):
        TaskPlan(markdown="", tasks=[_task()], guidance=_guidance(), blast_radius=_blast_radius())
    with pytest.raises(ValidationError):
        TaskPlan(markdown="# Tasks", tasks=[], guidance=_guidance(), blast_radius=_blast_radius())
    with pytest.raises(ValidationError):
        TaskPlan(markdown="# Tasks", tasks=[_task()], blast_radius=_blast_radius())  # type: ignore[call-arg]


def test_a_plan_only_task_plan_is_the_ordinary_shape() -> None:
    """The default run's artifact, asserted as a whole so the happy path is pinned too."""
    plan = TaskPlan(
        markdown="# Tasks\n\n- [ ] 1. Add the endpoint\n  - _Requirements: R-1_\n",
        tasks=[_task()],
        guidance=_guidance(),
        blast_radius=_blast_radius(),
    )
    assert plan.implemented is False
    assert plan.implementation is None
    assert plan.tasks[0].done is False
    assert plan.tasks[0].optional is False


# --- TaskPlan.unfinished / .deviations: the delivery half of the handover contract ----------------
#
# `unfinished` is the Developer's own account of the scope it did not deliver, and
# the validator makes the account unskippable: an implementing plan must name exactly the stories with an
# undone task, once each, with a reason; a plan-only run builds nothing and may name none. `deviations`
# is report-only. Both default to empty so a recorded `tasks.json` without them validates *when it is
# complete*.


#: "Not passed" for `_plan`, so that `None` can be passed and reach the coercion.
_ABSENT: Any = object()


def _plan(
    *tasks: Task,
    implementation: Implementation | None = None,
    unfinished: Any = _ABSENT,
    deviations: Any = _ABSENT,
) -> TaskPlan:
    """A `TaskPlan` over `tasks`, with the two delivery lists passed through untouched (`None` included,
    so the coercion is what these tests exercise rather than the fixture)."""
    fields: dict[str, Any] = {
        "markdown": "# Tasks\n\n- [ ] T1\n",
        "tasks": list(tasks),
        "guidance": _guidance(),
        "blast_radius": _blast_radius(),
        "implementation": implementation,
    }
    if unfinished is not _ABSENT:
        fields["unfinished"] = unfinished
    if deviations is not _ABSENT:
        fields["deviations"] = deviations
    return TaskPlan.model_validate(fields)


def _unfinished(
    story_id: str, reason: str = "ran out of budget after the first two stories"
) -> dict:
    return {"story_id": story_id, "reason": reason}


def _deviation(**kw: str) -> dict[str, str]:
    base = {
        "design_said": "`GET /reach` returns `{reach: int}`",
        "built": "`GET /reach` returns `{reach: int, companies: int}`",
        "why": "the existing consumer reads `companies` off the same response",
    }
    base.update(kw)
    return base


def test_a_pre_change_plan_validates_with_both_lists_empty() -> None:
    """Omitting the two lists and sending `null` for them
    both read as `[]`, so a complete plan recorded without them is
    accepted unchanged. The plan-only default shape carries neither list either."""
    complete = _plan(_task(id="T1", done=True), implementation=_implementation())
    assert complete.unfinished == [] and complete.deviations == []
    assert "unfinished" not in _plan(_task()).model_dump(exclude_defaults=True)

    nulls = TaskPlan.model_validate(
        {
            "markdown": "# Tasks",
            "tasks": [_task(id="T1", done=True)],
            "guidance": _guidance(),
            "blast_radius": _blast_radius(),
            "implementation": _implementation(),
            "unfinished": None,
            "deviations": None,
        }
    )
    assert nulls.unfinished == [] and nulls.deviations == [], "null reads as the empty list"


def test_an_implementing_plan_must_account_for_every_story_with_an_undone_task() -> None:
    """A plan that ticked S-1 and left S-2 untouched
    with nothing said about S-2 is refused. The error names the story."""
    with pytest.raises(ValidationError, match="S-2") as refused:
        _plan(
            _task(id="T1", story_ids=["S-1"], done=True),
            _task(id="T2", story_ids=["S-2"]),
            implementation=_implementation(),
        )
    assert "stories with an undone task and no entry" in str(refused.value)

    accounted = _plan(
        _task(id="T1", story_ids=["S-1"], done=True),
        _task(id="T2", story_ids=["S-2"]),
        implementation=_implementation(),
        unfinished=[_unfinished("S-2")],
    )
    assert [entry.story_id for entry in accounted.unfinished] == ["S-2"]


def test_an_entry_for_a_story_with_no_undone_task_is_refused() -> None:
    """The other direction: an entry restating what `done` already says is not an account, it is a
    contradiction - the ticks say S-1 was built, the entry says it was not."""
    with pytest.raises(ValidationError, match="S-1") as refused:
        _plan(
            _task(id="T1", story_ids=["S-1"], done=True),
            implementation=_implementation(),
            unfinished=[_unfinished("S-1")],
        )
    assert "entries for stories with no undone task" in str(refused.value)


def test_the_error_names_both_differences_at_once() -> None:
    """One message, both sets, so the Developer's one retry can fix both rather than learning them one
    refusal at a time - a refused structured-output emission costs the whole artifact again."""
    with pytest.raises(ValidationError) as refused:
        _plan(
            _task(id="T1", story_ids=["S-1"], done=True),
            _task(id="T2", story_ids=["S-2"]),
            _task(id="T3", story_ids=["S-3"]),
            implementation=_implementation(),
            unfinished=[_unfinished("S-1"), _unfinished("S-3")],
        )
    assert refused.value.error_count() == 1, "one message, not one per difference"
    message = refused.value.errors()[0]["msg"]
    assert "stories with an undone task and no entry: S-2" in message
    assert "entries for stories with no undone task: S-1" in message
    assert "S-3" not in message, "the story that was accounted for is not a difference"


def test_a_story_named_twice_in_unfinished_is_refused() -> None:
    """Two entries for one story is two reasons for one fact; the account renders one row per story."""
    with pytest.raises(ValidationError, match="S-2") as refused:
        _plan(
            _task(id="T1", story_ids=["S-1"], done=True),
            _task(id="T2", story_ids=["S-2"]),
            implementation=_implementation(),
            unfinished=[_unfinished("S-2"), _unfinished("S-2", "a second reason")],
        )
    assert "more than once" in str(refused.value)


def test_a_plan_only_plan_with_an_unfinished_entry_is_refused() -> None:
    """A plan-only run builds nothing; an unfinished entry would describe work nothing attempted."""
    with pytest.raises(ValidationError, match="plan-only") as refused:
        _plan(_task(id="T1", story_ids=["S-1"]), unfinished=[_unfinished("S-1")])
    assert "S-1" in str(refused.value)


def test_an_unattributed_undone_task_is_not_a_validator_error() -> None:
    """A task with no `story_ids` cannot be attributed to a story, so the validator has nothing to
    require an entry for; `task_gate`'s account reports it as unattributed instead."""
    plan = _plan(
        _task(id="T1", story_ids=["S-1"], done=True),
        _task(id="T2", story_ids=[]),
        implementation=_implementation(),
    )
    assert plan.unfinished == []
    assert [task.done for task in plan.tasks] == [True, False]


def test_an_unfinished_entry_and_a_deviation_need_their_text() -> None:
    """`min_length=1` on every prose field: an entry with no reason is a story id restating `done`,
    and a deviation with a blank side is not a deviation a reader can act on."""
    with pytest.raises(ValidationError):
        Unfinished(story_id="S-1", reason="")
    assert Unfinished(story_id="S-1", reason="budget").reason == "budget"
    for blank in ("design_said", "built", "why"):
        with pytest.raises(ValidationError):
            Deviation(**_deviation(**{blank: ""}))
    assert Deviation(**_deviation()).why

    # Deviations are report-only: a plan-only plan may carry them, and nothing checks them against the
    # ticks.
    plan = _plan(_task(id="T1", story_ids=["S-1"]), deviations=[_deviation()])
    assert len(plan.deviations) == 1


def test_the_new_lists_are_described_in_the_schema_the_developer_is_handed() -> None:
    """Pydantic emits no validator into the forced-output schema, so the rule the validator enforces has
    to be readable from the descriptions; and Strands advertises both lists as nullable, which is why
    they take `null` as `[]` (the `absent_list_is_empty` argument)."""
    from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

    schema = TaskPlan.model_json_schema()
    for name, model in (("unfinished", "Unfinished"), ("deviations", "Deviation")):
        field = schema["properties"][name]
        assert field["type"] == "array" and name not in schema["required"], name
        assert field["description"], f"{name} carries no description"
        assert schema["$defs"][model]["description"], f"{model} carries no docstring"
        # Every field is described; an example stays only where it is short.
        for prop, spec in schema["$defs"][model]["properties"].items():
            assert spec.get("description"), f"{model}.{prop}"

    advertised = StructuredOutputTool(TaskPlan).tool_spec["inputSchema"]["json"]["properties"]
    assert advertised["unfinished"]["type"] == ["array", "null"]
    assert advertised["deviations"]["type"] == ["array", "null"]


# --- IntegrationReport: "the build failed" is not "there was nothing to build" --------------------


def test_an_integration_report_can_say_the_workspace_was_not_there_to_build() -> None:
    """The two facts `build_ok=False` would otherwise carry alone, separable.

    With the run workspace absent from the build environment there is nothing of this run to build,
    and `build_ok=False` for that reason is not a statement about the generated code. Both values are
    expressible and neither is the default, so a report that says `workspace_present=False` is making
    a claim rather than falling back to one.
    """
    nothing_to_build = IntegrationReport(
        build_ok=False,
        workspace_present=False,
        tests_passed=0,
        tests_failed=0,
        status_markdown="the working directory held no project",
    )
    assert nothing_to_build.workspace_present is False

    really_failed = IntegrationReport(
        build_ok=False,
        workspace_present=True,
        tests_passed=0,
        tests_failed=2,
        status_markdown="compilation failed in two modules",
    )
    assert really_failed.workspace_present is True


def test_an_integration_report_that_never_mentions_the_workspace_loads_and_stays_unstated() -> None:
    """A payload without this field validates, and is not read as a claim either way.

    `None` is the third state on purpose: an
    unstated flag defaulting to `False` would have every such report asserting the workspace
    was missing, and defaulting to `True` would have every one of them asserting a build failure was
    real. Neither is something those reports said.
    """
    older_payload = {
        "build_ok": False,
        "tests_passed": 0,
        "tests_failed": 0,
        "failures": [],
        "status_markdown": "Build: failed",
    }
    report = IntegrationReport.model_validate(older_payload)
    assert report.workspace_present is None
    assert "workspace_present" not in report.model_dump(exclude_unset=True)


def test_an_integration_report_can_say_the_code_compiled_even_though_the_build_failed() -> None:
    """`compiled`: the second pair of facts `build_ok` would otherwise carry alone.

    `build_ok` is the build command's exit status, and on a corpus whose baseline already ships
    failing tests a non-zero exit is not a statement about the code.
    Both values are expressible and neither is the default, so a report that says
    `compiled=False` is making a claim rather than falling back to one.
    """
    tests_failed_only = IntegrationReport(
        build_ok=False,
        compiled=True,
        workspace_present=True,
        tests_passed=42,
        tests_failed=8,
        status_markdown="BUILD FAILURE from surefire only; both modules compiled",
    )
    assert tests_failed_only.build_ok is False
    assert tests_failed_only.compiled is True

    broken_tree = IntegrationReport(
        build_ok=False,
        compiled=False,
        workspace_present=True,
        tests_passed=0,
        tests_failed=0,
        status_markdown="javac: cannot find symbol",
    )
    assert broken_tree.compiled is False


def test_an_integration_report_that_never_mentions_compilation_loads_and_stays_unstated() -> None:
    """The same third state, for the same reason.

    A recorded `IntegrationReport` without the field has no compilation value to offer. Defaulting to
    `False` would have it accusing the generated code of not compiling, and defaulting to `True`
    would have it exonerating it. Neither is something the report said, so the field stays `None` and
    `nodes/terminal.py` renders `failed (compilation unstated)`.
    """
    older_payload = {
        "build_ok": False,
        "workspace_present": True,
        "tests_passed": 0,
        "tests_failed": 8,
        "failures": [],
        "status_markdown": "Build: failed",
    }
    report = IntegrationReport.model_validate(older_payload)
    assert report.compiled is None
    assert "compiled" not in report.model_dump(exclude_unset=True)


def test_an_integration_report_can_say_the_stage_never_finished() -> None:
    """`did_not_finish`: the one thing in this report the *pipeline* may write.

    `nodes/integration.py` builds one of these when an exception escapes the role, so that a failure
    inside the Executer costs the run its build verdict and not the run. The shape asserted here is
    exactly what that node produces, and each `None` is load-bearing: with the stage cut short nothing
    observed a compilation and nothing checked the workspace, so claiming either way would be the
    pipeline putting words in a report's mouth — the same argument that makes both of those fields
    three-state.
    """
    unfinished = IntegrationReport(
        build_ok=False,
        compiled=None,
        workspace_present=None,
        tests_passed=0,
        tests_failed=0,
        failures=["EventLoopException: path '/tmp/x/pom.xml' resolves outside the run workspace"],
        status_markdown="written by the pipeline, not by the Executer",
        did_not_finish="EventLoopException: path '/tmp/x/pom.xml' resolves outside the run workspace",
    )
    assert unfinished.did_not_finish is not None
    assert unfinished.build_ok is False
    assert unfinished.compiled is None and unfinished.workspace_present is None


def test_an_integration_report_that_finished_stays_silent_about_not_finishing() -> None:
    """The default, and it is the same argument as `compiled`'s and `workspace_present`'s.

    A report from a stage that ran to the end has nothing to say
    here. `None` keeps it silent; `""` would make "the field was never set" and "the reason is
    empty" the same value, and any non-`None` default would have every recorded report claiming its
    stage was cut short.
    """
    older_payload = {
        "build_ok": True,
        "compiled": True,
        "workspace_present": True,
        "tests_passed": 3,
        "tests_failed": 0,
        "failures": [],
        "status_markdown": "green",
    }
    report = IntegrationReport.model_validate(older_payload)
    assert report.did_not_finish is None
    assert "did_not_finish" not in report.model_dump(exclude_unset=True)


def test_the_field_the_pipeline_owns_says_so_in_the_schema_the_model_is_handed() -> None:
    """The `#:` comments above this field are for readers of the file; the model never sees one.

    Pydantic does not put them in `model_json_schema()`, and that schema *is* the forced-output tool
    definition the Executer fills — so without a description this field would reach the model as a
    string-or-null called "Did Not Finish", with no explanation. The cost of a filler value
    there is the whole build line: `nodes/terminal.py::_build_state` reads this field first and
    short-circuits, so a fully green report renders `not attempted (the integration pass did not finish)`.

    Asserted on the schema rather than on the model, because the schema is the artifact that crosses to
    the model, and asserted on content rather than on presence — a description that did not say to leave
    it alone would satisfy the weaker check while closing nothing.
    """
    field = IntegrationReport.model_json_schema()["properties"]["did_not_finish"]
    description = field.get("description", "")
    assert "Leave this null" in description
    assert (
        "build_ok false, not this" in description
    ), "the confusable case is a build that ran and failed, so the description has to name it"
    # And the field is optional with a `None` default: a description does not turn it into
    # something every report has to answer.
    assert field.get("default", "missing") is None
    assert "did_not_finish" not in IntegrationReport.model_json_schema().get("required", [])


def test_an_ears_sub_clause_citation_resolves_to_its_requirement() -> None:
    """An EARS sub-clause citation resolves to the requirement it belongs to.

    `requirements.md` is authored in EARS style, so requirement 1's acceptance criteria are numbered
    `1.1`, `1.2`, ... - and both the steering file the Developer follows and the example `tasks.md` it
    is shown cite work at that granularity (`_Requirements: 1.1, 1.4, 5.2, 5.5_`), while a
    `RequirementSet` numbers its requirements `1`..`7`. Comparing the two by equality would refuse
    the citation format the product instructs.
    """
    known = ["1", "2", "3", "4", "5", "6", "7"]
    assert resolve_requirement_id("1.4", known) == "1"
    assert resolve_requirement_id("7.12", known) == "7"
    assert resolve_requirement_id("3", known) == "3"


def test_the_most_specific_known_requirement_wins() -> None:
    """A requirement set that numbers sub-clauses itself must not have them collapsed to the parent."""
    assert resolve_requirement_id("1.4.2", ["1", "1.4"]) == "1.4"
    assert resolve_requirement_id("1.4.2", ["1"]) == "1"


def test_a_citation_resolving_to_nothing_is_still_unknown() -> None:
    """`9.1` against seven requirements is an error, not a pass.

    This is the half that must not be loosened. Accepting any dotted string would turn the
    traceability check into a formality, and the check is the customer's requirement.
    """
    known = ["1", "2", "3"]
    assert resolve_requirement_id("9.1", known) is None
    assert resolve_requirement_id("9", known) is None
    # `R1` against `1` is the same requirement spelled with a prefix, and resolves; the
    # dotted strings above that trace to nothing are the half that stays refused.
    assert resolve_requirement_id("R1", known) == "1"
    assert resolve_requirement_id("", known) is None
    assert resolve_requirement_id("  ", known) is None
    assert resolve_requirement_id("1.4", []) is None


# --- `None` on an optional list field. ---
#
# Strands advertises every field carrying a default as nullable - `UserStory.integration_points`
# reaches the model as `{"type": ["array", "null"]}`. A refused structured-output emission
# costs the whole artifact again, so `absent_list_is_empty` makes the advertisement true.

#: Every optional list field, with a factory that builds its model with that field set to `None`. Written
#: out rather than derived from `model_fields`, so adding a twelfth optional list field fails
#: `test_every_optional_list_field_is_covered` below instead of silently going uncovered.
OPTIONAL_LIST_FIELDS: list[tuple[str, str, Any]] = [
    # Who must produce each outcome.
    (
        "Requirement",
        "producers",
        lambda v: Requirement(
            id="1",
            statement="s",
            input="i",
            logic="l",
            measurable_output="m",
            acceptance_criteria=["a"],
            producers=v,
        ),
    ),
    # The ask's looked-up terms.
    (
        "Requirement",
        "scope_terms",
        lambda v: Requirement(
            id="1",
            statement="s",
            input="i",
            logic="l",
            measurable_output="m",
            acceptance_criteria=["a"],
            scope_terms=v,
        ),
    ),
    # What a story emits for other code to consume.
    (
        "UserStory",
        "emits",
        lambda v: UserStory(
            id="S-1",
            requirement_ids=["1"],
            title="t",
            description="d",
            test_plan=["p"],
            measurable_done="m",
            emits=v,
        ),
    ),
    # What a story names without having read it.
    (
        "UserStory",
        "assumed",
        lambda v: UserStory(
            id="S-1",
            requirement_ids=["1"],
            title="t",
            description="d",
            test_plan=["p"],
            measurable_done="m",
            assumed=v,
        ),
    ),
    # What a story shares.
    (
        "UserStory",
        "shared_conventions",
        lambda v: UserStory(
            id="S-1",
            requirement_ids=["1"],
            title="t",
            description="d",
            test_plan=["p"],
            measurable_done="m",
            shared_conventions=v,
        ),
    ),
    (
        "SharedConvention",
        "shared_with",
        lambda v: SharedConvention(name="n", kind="other", value="v", owner="S-1", shared_with=v),
    ),
    (
        "ScopeTerm",
        "evidence",
        lambda v: ScopeTerm(term="staff", kind="actor", resolution="undecided", evidence=v),
    ),
    (
        "GuidanceRecord",
        "sources",
        lambda v: GuidanceRecord(
            queries=["q"], fallback_used=True, fallback_file="f.md", summary="s", sources=v
        ),
    ),
    (
        "Requirement",
        "existing_surfaces",
        lambda v: Requirement(
            id="1",
            statement="s",
            input="i",
            logic="l",
            measurable_output="o",
            acceptance_criteria=["c"],
            existing_surfaces=v,
        ),
    ),
    (
        "RequirementSet",
        "requirements",
        lambda v: RequirementSet(status="blocked", blocked_reason="r", requirements=v),
    ),
    # Written by the validator, never asked of the model - coerced like every optional list all
    # the same.
    (
        "RequirementSet",
        "scope_reasked",
        lambda v: RequirementSet(status="blocked", blocked_reason="r", scope_reasked=v),
    ),
    (
        "RequirementSet",
        "scope_unresolved_basis",
        lambda v: RequirementSet(status="blocked", blocked_reason="r", scope_unresolved_basis=v),
    ),
    # The Architect's decisions.
    (
        "Design",
        "scope_decisions",
        lambda v: Design(
            markdown="# design",
            stories=[_story()],
            guidance=_guidance(),
            blast_radius=_blast_radius(),
            scope_decisions=v,
        ),
    ),
    ("UserStory", "depends_on", lambda v: _story(depends_on=v)),
    ("UserStory", "integration_points", lambda v: _story(integration_points=v)),
    # An optional list field
    # on this model is advertised to the architect as `["array","null"]`, so one without the
    # coercion is a field the model is told may be null and is then refused for sending, at
    # the cost of the whole `Design` artifact.
    ("UserStory", "writes_under", lambda v: _story(writes_under=v)),
    (
        "Implementation",
        "files_added",
        lambda v: Implementation(
            requirement_ids=["1"], tests_added=["t"], test_command="mvn test", files_added=v
        ),
    ),
    (
        "Implementation",
        "files_modified",
        lambda v: Implementation(
            requirement_ids=["1"], tests_added=["t"], test_command="mvn test", files_modified=v
        ),
    ),
    (
        "Task",
        "story_ids",
        lambda v: Task(id="1", title="t", requirement_ids=["1"], steps=["s"], story_ids=v),
    ),
    (
        "Task",
        "depends_on",
        lambda v: Task(id="1", title="t", requirement_ids=["1"], steps=["s"], depends_on=v),
    ),
    # Optional: a task is a one-line checklist entry, and the
    # "at most three" cap sits on `authoring.AuthoredTask`, the detail call's output model, not here.
    (
        "Task",
        "steps",
        lambda v: Task(id="1", title="t", requirement_ids=["1"], steps=v),
    ),
    (
        "IntegrationReport",
        "failures",
        lambda v: IntegrationReport(
            build_ok=True, tests_passed=1, tests_failed=0, status_markdown="s", failures=v
        ),
    ),
    # The pass's list.
    (
        "IntegrationReport",
        "convention_divergences",
        lambda v: IntegrationReport(
            build_ok=True,
            tests_passed=1,
            tests_failed=0,
            status_markdown="s",
            convention_divergences=v,
        ),
    ),
    # The blast-radius record: three list fields on it and one on `Impact`, all
    # advertised to the architect and the Developer as `["array","null"]`.
    ("Impact", "files", lambda v: _impact(files=v)),
    ("BlastRadius", "changed", lambda v: _blast_radius(changed=v)),
    ("BlastRadius", "traced", lambda v: _blast_radius(traced=v)),
    ("BlastRadius", "impacts", lambda v: _blast_radius(impacts=v)),
    # The delivery half of the handover contract: two lists on `TaskPlan`, both
    # advertised to the Developer as `["array","null"]`. Built over a complete implementing plan, the
    # one shape on which `unfinished` may be empty *and* an implementation is attached.
    (
        "TaskPlan",
        "unfinished",
        lambda v: _plan(_task(id="T1", done=True), implementation=_implementation(), unfinished=v),
    ),
    (
        "TaskPlan",
        "deviations",
        lambda v: _plan(_task(id="T1", done=True), implementation=_implementation(), deviations=v),
    ),
    # The test-repair policy: the
    # Developer's declared repairs and the Executer's two readings of the preflight's list, all three
    # advertised to their model as `["array","null"]`.
    (
        "Implementation",
        "repaired_tests",
        lambda v: Implementation(
            requirement_ids=["1"], tests_added=["t"], test_command="mvn test", repaired_tests=v
        ),
    ),
    (
        "IntegrationReport",
        "baseline_failing",
        lambda v: IntegrationReport(
            build_ok=True, tests_passed=1, tests_failed=0, status_markdown="s", baseline_failing=v
        ),
    ),
    (
        "IntegrationReport",
        "repaired_tests",
        lambda v: IntegrationReport(
            build_ok=True, tests_passed=1, tests_failed=0, status_markdown="s", repaired_tests=v
        ),
    ),
    # The Developers' own verification record:
    # the three lists a child fills about its own build, all advertised as nullable.
    ("Verification", "failing", lambda v: Verification(failing=v)),
    ("Verification", "repaired", lambda v: Verification(repaired=v)),
    ("Verification", "module_scope", lambda v: Verification(module_scope=v)),
    # One repository's failures.
    ("RepositoryResult", "failures", lambda v: RepositoryResult(build_ok=True, failures=v)),
]


@pytest.mark.parametrize(
    ("model", "field", "build"), OPTIONAL_LIST_FIELDS, ids=lambda x: x if isinstance(x, str) else ""
)
def test_null_on_an_optional_list_field_is_the_empty_list(
    model: str, field: str, build: Any
) -> None:
    """`None` behaves exactly as omitting the field does, which is what makes it safe.

    Each of these declares `Field(default_factory=list)`, so omission is already legal and already
    yields `[]`. Mapping `None` to the same value adds no ambiguity the default did not already carry -
    which is the answer to the obvious objection, that `[]` is an affirmative claim on fields like
    `Implementation.files_added` where `nodes/workspace.py` checks each claim against git. It is; and
    omission already makes it.
    """
    assert getattr(build(None), field) == [], f"{model}.{field}"
    assert getattr(build([]), field) == [], "and an explicit empty list is unchanged"


def test_every_optional_list_field_is_covered_by_the_coercion() -> None:
    """Derived from the models themselves, so a twelfth optional list field cannot go uncovered."""
    from autonomous_agent import contracts

    declared = {
        (name, field)
        for name in dir(contracts)
        if isinstance(model := getattr(contracts, name), type)
        and issubclass(model, BaseModel)
        and model is not BaseModel
        for field, info in model.model_fields.items()
        if info.default_factory is list
    }
    assert declared == {(m, f) for m, f, _ in OPTIONAL_LIST_FIELDS}, (
        "an optional list field was added or removed without updating OPTIONAL_LIST_FIELDS - which is "
        "the list every case in this section is driven from"
    )


def test_the_coercion_does_not_wrap_a_lone_object_or_a_bare_string() -> None:
    """Deliberately narrow.

    A lone object is not a shape the artifacts carry, so
    wrapping one would be speculation. A bare string is worse than speculation: wrapping
    `"1.2, 3.1"` would silently accept one malformed citation where the model meant two.
    Both stay refused.
    """
    point = {"service": "s", "api": "a", "direction": "pull", "evidence": "r@main::m.f"}
    for kwargs in (
        {"integration_points": point},
        {"depends_on": "S2"},
        {"requirement_ids": "1.2, 3.1"},
    ):
        with pytest.raises(ValidationError):
            _story(**kwargs)


def test_null_is_still_refused_on_a_required_list_field() -> None:
    """A required field is advertised to the model as a plain `array`, so null is not invited there.

    `[]` is invalid on a `min_length=1` field anyway, so accepting null would change only the message -
    and leaving it refused keeps the coercion's justification exact: it exists because the schema
    *promised* null, and here it did not.
    """
    for kwargs in ({"test_plan": None}, {"requirement_ids": None}):
        with pytest.raises(ValidationError):
            _story(**kwargs)
    with pytest.raises(ValidationError):
        Design(markdown="m", stories=None, guidance=_guidance(), blast_radius=_blast_radius())


def test_the_measured_rejection_is_now_accepted() -> None:
    """A `Design` whose story sends `null` for `integration_points` is accepted.

    Without the coercion it is refused with
    `Field 'stories -> 1 -> integration_points': Input should be a valid list`, costing a full
    re-emission of the artifact; a story with no integration points is a common case.
    """
    design = Design(
        markdown="# Design",
        guidance=_guidance(),
        blast_radius=_blast_radius(),
        stories=[
            _story(id="S1"),
            _story(id="S2", integration_points=None),
        ],
    )
    assert design.stories[1].integration_points == []


def test_strands_still_advertises_these_fields_as_nullable() -> None:
    """The characterisation test the coercion's justification rests on.

    If a future Strands stops adding `"null"` to an optional field's type, the argument in
    `absent_list_is_empty` - "the model was told null was legal" - stops being true, and this coercion
    becomes a convenience rather than a correction. That is worth failing a test over, because the
    docstring would then be wrong about the SDK rather than merely generous.
    """
    from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

    schema = StructuredOutputTool(Design).tool_spec["inputSchema"]["json"]
    story = schema["properties"]["stories"]["items"]["properties"]
    assert story["integration_points"]["type"] == ["array", "null"], "optional: null advertised"
    assert story["depends_on"]["type"] == ["array", "null"]
    assert schema["properties"]["stories"]["type"] == "array", "required: null not advertised"


def test_absent_list_is_empty_passes_everything_else_through_untouched() -> None:
    """A before-validator on every optional list field must not have opinions about anything but
    `None`."""
    from autonomous_agent.contracts import absent_list_is_empty

    assert absent_list_is_empty(None) == []
    for value in ([], ["a"], "s", 3, {"k": "v"}, [{"k": "v"}]):
        assert absent_list_is_empty(value) is value


# --- Deviation: point at the design, do not quote it ------------------------------------------------

POINTER_RULE = "name the story and the test-plan item or note section"


def test_a_deviation_points_at_the_design_instead_of_quoting_it() -> None:
    """`design_said` is a pointer - the story and the test-plan item or note
    section the code departs from - not a quotation. The field description is what the model reads
    (pydantic emits it into the tool schema), so the rule and a pointer-shaped example live there; and
    the Developer's `deviations` sentence - the run section composed into its system prompt - and
    `developer.md` carry the same phrase."""
    from pathlib import Path

    from autonomous_agent.roles.factory import _developer_run_section

    design_said = Deviation.model_json_schema()["properties"]["design_said"]
    description = design_said["description"]
    # The description is the bounded one - the pointer's shape and the rule.
    assert "test_plan[" in description and "note section" in description
    assert "pointer" in description.lower() and "Not a quotation" in description
    for example in design_said.get("examples", []):
        assert re.match(r"^S-\d+ ", example) or example.startswith("notes/"), example
        assert "`" not in example, f"the example quotes the design: {example!r}"

    for run_section in (
        _developer_run_section(None, False),
        _developer_run_section(
            Path("/workspace"), True, shell=True, story="S-1"
        ),  # nosec B604 - keyword of a prompt builder, no process is started
    ):
        assert POINTER_RULE in run_section
    developer_md = (
        Path(__file__).resolve().parents[2]
        / "autonomous_agent"
        / "grounding"
        / "prompts"
        / "developer.md"
    ).read_text(encoding="utf-8")
    assert POINTER_RULE in developer_md


def test_a_recorded_long_design_said_still_parses() -> None:
    """No `max_length`: the rule is in the prompt and the description, not the schema, so a recorded
    plan with a 3,000-char quoted `design_said` loads for rendering."""
    long_quote = "the design said " * 200
    assert len(long_quote) >= 3_000
    deviation = Deviation(**_deviation(design_said=long_quote))
    assert deviation.design_said == long_quote
    plan = _plan(_task(id="T1", story_ids=["S-1"]), deviations=[_deviation(design_said=long_quote)])
    assert plan.deviations[0].design_said == long_quote
