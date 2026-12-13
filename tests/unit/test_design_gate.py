"""`nodes/design_gate.py`: the deterministic gate between the Solutions-Architect and the Developer.

Each role runs exactly once, so the gate checks traceability and deliverability, and a refusal
reaches a human instead of a traceback.

Every string in the `REVIEW_TIME_PATTERNS` cases below is quoted from the `design.json` files of
a recorded run (`s1-local-validation-v1`, `aa-runs/local-validation-v1-b-*`), so a pattern
that stops matching one of these has stopped matching the thing it was written for. An item that
slips past is committed as a test nobody rejects.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from strands.multiagent.base import NodeResult, Status

from autonomous_agent.activity import recount_events
from autonomous_agent.config import DEFAULT_SEGMENT_BATCH, Settings
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Impact,
    IntegrationPoint,
    UserStory,
)
from autonomous_agent.grounding.blast_radius import BLAST_RADIUS_NODE, DESIGN_IMPACTS_KEY
from autonomous_agent.ledger import (
    RunLedger,
    append_trace,
    new_run,
    read_trace,
    shared_dir,
    write_shared,
)
from autonomous_agent.nodes.base import extract_json_object, node_result, payload_of
from autonomous_agent.nodes.delivery import (
    DELIVERY_KEY,
    SCOPE_EVERY_STORY,
    DeliverySchedule,
    delivery_schedule,
)
from autonomous_agent.nodes.design_gate import (
    DESIGN_KEY,
    HANDOFF_NOTE_HEADING,
    TraceabilityError,
    UndeliverableTestPlan,
    build_design_gate,
    defer_review_time_items,
    design_ready,
    design_rejected,
    parse_design,
    review_time_items,
    validate_traceability,
)
from autonomous_agent.nodes.render import OVERVIEW_SOFT_LIMIT_CHARS, render_design
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.segments import (
    DesignSketch,
    StorySkeleton,
    assemble_design,
    batch,
)
from autonomous_agent.nodes.shared_pages import (
    SHARED_PATHS,
    blast_radius_page,
    conventions_page,
    delivery_page,
    design_overview_page,
    guidance_page,
    handoff_note,
    stories_index,
    story_page,
    story_path,
)
from autonomous_agent.nodes.terminal import (
    DESIGN_REJECTED,
    HALT_REASON_KEY,
    OVERLAP_KEY,
    VERBOSITY_KEY,
    traceability_matrix,
    uncovered_requirements,
)
from autonomous_agent.overlap import OVERLAP
from autonomous_agent.verbosity import FIELD_BUDGETS, VERBOSITY

GUIDANCE = GuidanceRecord(
    queries=["design document template", "API conventions"],
    sources=["wiki@main::Engineering Standards"],
    fallback_used=False,
    summary="designs state integration points per service and a test plan per story",
)

#: The purely additive record: valid beside any set of stories, because it names none.
BLAST_RADIUS = BlastRadius(summary="purely additive: no existing component is changed")


def story(
    sid: str,
    depends_on: list[str] | None = None,
    reqs: list[str] | None = None,
    test_plan: list[str] | None = None,
) -> UserStory:
    """A minimal valid `UserStory`.

    Public rather than `_story` because other test modules import it.
    """
    return UserStory(
        id=sid,
        requirement_ids=reqs or ["R-1"],
        title=sid,
        description="d",
        depends_on=depends_on or [],
        integration_points=[
            IntegrationPoint(service="s", api="a", direction="pull", evidence="s@main::m.f")
        ],
        test_plan=test_plan or ["t"],
        measurable_done="m",
    )


def design(*stories: UserStory, markdown: str = "# d") -> Design:
    return Design(
        markdown=markdown, stories=list(stories), guidance=GUIDANCE, blast_radius=BLAST_RADIUS
    )


def _ledger(tmp_path: Path, requirement_ids: list[str] | None = None) -> RunLedger:
    """A ledger as `req_gate` leaves it: the ids every gate joins on, and the requirement *text*.

    Both, because this gate hands both on. `req_gate` writes them together, so a fixture that
    wrote only the ids would test a ledger no run produces — and would quietly exercise the
    degradation path in every test instead of the one that is about it.
    """
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = requirement_ids or ["R-1"]
    led[REQUIREMENTS_KEY] = [
        {"id": rid, "statement": f"the system shall {rid}", "acceptance_criteria": [f"{rid}.1 so"]}
        for rid in led["requirement_ids"]
    ]
    return led


def _state(payload: object) -> SimpleNamespace:
    inner = node_result("design_gate", payload)
    return SimpleNamespace(
        results={"design_gate": NodeResult(result=inner, status=Status.COMPLETED)}
    )


#
# Traceability. A set difference over ids, which is why it is code rather than a model's judgement —
# and why it is checked against `ledger["requirement_ids"]` rather than against anything the design
# says about its own coverage.
#


def test_a_story_citing_an_unknown_requirement_is_an_error() -> None:
    with pytest.raises(TraceabilityError, match="R-9"):
        validate_traceability(design(story("S-1", reqs=["R-9"])), ["R-1"])


def test_every_requirement_must_be_covered_by_some_story() -> None:
    with pytest.raises(TraceabilityError, match="R-2"):
        validate_traceability(design(story("S-1", reqs=["R-1"])), ["R-1", "R-2"])


def test_a_fully_traced_design_validates() -> None:
    validate_traceability(design(story("S-1", reqs=["R-1", "R-2"])), ["R-1", "R-2"])


def test_a_prompt_quoting_json_does_not_shadow_the_design() -> None:
    text = (
        'Original Task: emit {"reach": 123} from the new service\n'
        "\nInputs from previous nodes:\n\nFrom architect_design:\n  - Agent: "
        + design(story("S-1")).model_dump_json()
    )
    assert [s.id for s in parse_design(text).stories] == ["S-1"]


def test_parse_rejects_text_with_no_design() -> None:
    with pytest.raises(ValueError, match="no Design"):
        parse_design("I thought about it and here are some thoughts.")


#
# Review-time verifications that no developer can discharge inside the module.
#


def test_a_git_diff_containment_item_is_deferred() -> None:
    item = (
        "git diff --name-only: every path starts inside the ts-station-service repository; "
        "assert zero entries under ts-common or ts-admin-basic-info-service."
    )
    assert [name for _, name in review_time_items([item])] == ["vcs_command"]


def test_a_git_status_item_about_another_repository_is_deferred() -> None:
    item = (
        "Confirm via git status that ts-admin-basic-info-service has zero modified files, "
        "and that its addStation flow requires no code change."
    )
    assert review_time_items([item])


def test_a_diff_inspection_item_is_deferred() -> None:
    for item in (
        "Inspect Station.java diff: unchanged, no @NotBlank/@NotNull/NOT NULL column additions.",
        (
            "Diff check: StationRepository, Station, StationController, StationService and "
            "ts-common files are unchanged."
        ),
        (
            "Confirm StationServiceImpl.update and the PUT /stations route are absent from the "
            "diff, i.e. the update path gained no validation."
        ),
        "A diff whose changed-file list lies entirely within the ts-station-service repository.",
    ):
        assert [name for _, name in review_time_items([item])] == ["diff_shape"], item


def test_a_cross_repo_build_item_is_deferred() -> None:
    for item in (
        (
            "mvn -q test in ts-admin-basic-info-service: green with no source edits, confirming "
            "the relayed envelope still satisfies AdminBasicInfoServiceImplTest.testAddStation."
        ),
        (
            "Run the ts-admin-basic-info-service test suite unchanged to confirm no cross-repo "
            "breakage."
        ),
        (
            "Assert fdse.microservice.entity.Station source files are unchanged, so no dependent "
            "repository needs recompiling."
        ),
    ):
        assert [name for _, name in review_time_items([item])] == ["repository_scope"], item


def test_a_containment_claim_with_no_git_command_is_still_deferred() -> None:
    """b-1 S4's claim with the command elided: the *property* is what makes an item review-time,
    not the tool it happens to name."""
    item = "Assert every changed path is inside the ts-station-service repository."
    assert [name for _, name in review_time_items([item])] == ["repository_scope"]


def test_a_spring_dao_named_repository_is_not_a_repository_boundary() -> None:
    """The word that trips this pattern in a Java service is nearly always a DAO."""
    for item in (
        (
            "Unit: with a mocked StationRepository, an invalid-name create triggers "
            "verifyNoInteractions(stationRepository)."
        ),
        "Unit: a blank name is rejected and the repository is never touched.",
        (
            'Unit: create(new Station(""), headers) returns the same failure Response and '
            "performs no repository interaction."
        ),
    ):
        assert review_time_items([item]) == [], item


def test_a_booted_service_item_is_deferred() -> None:
    for item in (
        (
            "Boot the service (or exercise the seeder path) and confirm the seeded station count "
            "equals the pre-change count."
        ),
        (
            "Boot the service (or invoke InitData.run against a mocked store) and assert the set "
            "of seeded station names equals the pre-change set."
        ),
        (
            "Start the application (or exercise the InitData path in a local run) and assert the "
            "number and names of created stations match the pre-change list exactly."
        ),
        (
            'Send POST /api/v1/stationservice/stations with {"name": null} against the running '
            "ts-station-service and assert the body is {status:0, msg:<validation message>}."
        ),
    ):
        assert [name for _, name in review_time_items([item])] == ["booted_service"], item


def test_a_mutate_then_restore_item_is_deferred() -> None:
    for item in (
        (
            "Temporarily revert the guard in StationServiceImpl.create: all three new tests fail "
            "(demonstrating they pin the new rule), then restore."
        ),
        (
            "Assert the ordering test fails if the guard were moved after findByName (verify by "
            "temporarily reordering locally, then restoring)."
        ),
        (
            "Run the new tests against the pre-S1 code (or a stubbed no-guard build) to confirm "
            "at least the null-name and whitespace cases fail there."
        ),
    ):
        assert [name for _, name in review_time_items([item])] == ["mutate_then_restore"], item


#
# The boundary in the other direction. Each of these is a test a developer can write and a runner
# can execute inside the module, and each one lands within a word or two of a pattern above.
#


def test_a_unit_assertion_about_pre_change_behaviour_is_kept() -> None:
    for item in (
        (
            "Unit: create with a non-blank name already present still returns the pre-change "
            "'already exists' failure Response (status and message unchanged) and does not save."
        ),
        (
            "Unit: create(new Station(null), headers) returns non-null Response with status 0 and "
            "the blank-name message; verify(stationRepository, never()).save(any())."
        ),
        "mvn -q test in ts-station-service: full suite green, including all non-create tests.",
        (
            "Compile check: fdse.microservice.service.StationService is untouched and "
            "StationServiceImpl still satisfies it."
        ),
    ):
        assert review_time_items([item]) == [], item


def test_the_word_diff_alone_does_not_defer_an_item() -> None:
    """`diff` is a perfectly ordinary word in a test about diffing, so it never matches alone."""
    for item in (
        "Assert the JSON diff between the two payloads is empty.",
        "Assert the diff renderer marks unchanged lines with a single leading space.",
        "Assert DiffParser.parse handles a git-style patch header with no trailing newline.",
    ):
        assert review_time_items([item]) == [], item


def test_asserting_a_files_contents_is_kept() -> None:
    """A story may legitimately have to assert what is in a file — that is a filesystem fact the
    test itself can establish, unlike a fact about the diff."""
    for item in (
        "Assert the generated migration file contains the new NOT NULL column definition.",
        "Assert application.yml is unchanged after the loader runs in dry-run mode.",
        "Assert the fixture file under src/test/resources is byte-identical to the golden copy.",
    ):
        assert review_time_items([item]) == [], item


def test_an_in_process_spring_context_test_is_kept() -> None:
    """Starting a context *inside the test runner* is not booting a service."""
    for item in (
        (
            "Start the application context with @SpringBootTest and assert the seeder bean "
            "registers 20 stations."
        ),
        (
            'MockMvc/standalone test: POST /api/v1/stationservice/stations with {"name": null} '
            "-> HTTP 200, body.status == 0."
        ),
        (
            "Start the application with an embedded H2 datasource and assert InitData.run seeds "
            "20 stations."
        ),
    ):
        assert review_time_items([item]) == [], item


def test_a_restore_endpoint_test_is_kept() -> None:
    for item in (
        "Assert POST /restore returns 200 and the soft-deleted record is restored.",
        "Assert the retry policy reverts to the default backoff after a successful call.",
    ):
        assert review_time_items([item]) == [], item


#
# What deferral does with a hit.
#


def test_a_story_keeps_its_buildable_items_and_loses_the_rest() -> None:
    subject = design(
        story(
            "S-1",
            test_plan=[
                "Unit: create(new Station(null), headers) returns status 0 and never saves.",
                "git diff --name-only: every path starts inside the ts-station-service repository.",
                "mvn -q test in ts-station-service: full suite green.",
            ],
        )
    )
    buildable, deferred = defer_review_time_items(subject)
    assert buildable.stories[0].test_plan == [
        "Unit: create(new Station(null), headers) returns status 0 and never saves.",
        "mvn -q test in ts-station-service: full suite green.",
    ]
    assert deferred == {
        "S-1": ["git diff --name-only: every path starts inside the ts-station-service repository."]
    }
    # The architect's own design document is never rewritten: the deferred verifications stay
    # stated there, which is the copy a human is handed.
    assert buildable.markdown == subject.markdown


def test_a_clean_design_is_returned_unchanged() -> None:
    subject = design(story("S-1"), story("S-2"))
    buildable, deferred = defer_review_time_items(subject)
    assert deferred == {}
    assert buildable == subject


def test_a_story_with_nothing_left_to_build_is_an_error() -> None:
    """The one case deferral cannot repair, so it is the one case that reaches a human."""
    subject = design(
        story("S-1"),
        story(
            "S-2",
            test_plan=[
                "git diff --name-only: every path starts inside the ts-station-service repository.",
                "Confirm via git status that ts-admin-basic-info-service has zero modified files.",
            ],
        ),
    )
    with pytest.raises(UndeliverableTestPlan) as caught:
        defer_review_time_items(subject)
    # Names the story and quotes every item, because a human opening HALT.md has to be able to see
    # which verification the architect had no developer-side counterpart for.
    assert "S-2" in str(caught.value)
    assert "git diff --name-only" in str(caught.value)
    assert isinstance(caught.value, TraceabilityError)


#
# The node. Two exits, and a refusal that is a decision the graph made rather than a traceback a
# backstop caught.
#


async def test_the_gate_hands_the_buildable_design_downstream(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    subject = design(
        story(
            "S-1",
            test_plan=[
                "Unit: a blank name is rejected and the repository is never touched.",
                "Boot the service and confirm the seeded station count is unchanged.",
            ],
        )
    )
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    # The Developer is handed a note and reads the design from the ledger and the pages, so
    # "downstream" is `ledger["design"]` and `shared/stories/S-1.md`. Both must be the buildable plan.
    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    assert Design.model_validate(led[DESIGN_KEY]).stories[0].test_plan == [
        "Unit: a blank name is rejected and the repository is never touched."
    ]
    assert "Boot the service" not in (shared_dir(led) / story_path("S-1")).read_text(
        encoding="utf-8"
    )
    # design.json must describe what the Developer was actually asked to build, or the artifact is a
    # claim about a design nobody received.
    on_disk = parse_design((Path(led["run_dir"]) / "design.json").read_text())
    assert on_disk.stories[0].test_plan == [
        "Unit: a blank name is rejected and the repository is never touched."
    ]
    assert led["review_time_verifications"] == {
        "S-1": ["Boot the service and confirm the seeded station count is unchanged."]
    }
    event = next(e for e in read_trace(led) if e["node"] == "design_gate")
    assert event["review_time_verifications"] == {
        "S-1": ["Boot the service and confirm the seeded station count is unchanged."]
    }


async def test_the_gate_points_the_developer_at_the_requirement_pages_and_stashes_the_design(
    tmp_path: Path,
) -> None:
    """The Developer must be able to *read* a requirement, not only cite its id.

    `req_gate` writes one page per requirement under `shared/requirements/` and this gate hands over
    a **note** that names that directory (with the first id as the example); the design goes to
    `ledger["design"]` and to pages of its own. The note points at the pages and carries neither the
    requirement text nor the design, and the design is on the ledger for the dispatcher.

    No second edge into `developer` carries them: an
    extra incoming edge would make whether the Developer runs at all depend on whether Strands fires a
    node on *all* or *any* satisfied edge, which is a behaviour risk on the run's most important safety
    path. The note needs no graph change, so the acyclic property and both of this gate's exits are
    untouched.
    """
    led = _ledger(tmp_path, ["1", "2"])
    led[REQUIREMENTS_KEY] = [
        {
            "id": "1",
            "statement": "The system shall reject a station whose name is blank.",
            "acceptance_criteria": ["1.1 WHEN the name is blank THEN the request is rejected"],
        },
        {
            "id": "2",
            "statement": "The system shall seed the station table on first boot.",
            "acceptance_criteria": ["2.1 WHEN the table is empty THEN the seed rows are written"],
        },
    ]
    subject = design(story("S-1", reqs=["1"]), story("S-2", reqs=["2"]))

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    text = payload_of(result.results["design_gate"])

    assert text.startswith(HANDOFF_NOTE_HEADING)
    assert (
        "- `requirements/` — one file per requirement; read `requirements/1.md` when you need 1"
        in text
    )
    # The words are on the pages, not in the note — a substring check, because this is what the model
    # reads.
    assert "name is blank" not in text
    assert "seed the station table" not in text
    assert extract_json_object(text) is None, "no JSON travels"
    # The design is on the ledger, validated, for the dispatcher (`dev_pool.DevPool`) to read.
    assert [s["id"] for s in led[DESIGN_KEY]["stories"]] == ["S-1", "S-2"]
    assert [s.id for s in Design.model_validate(led[DESIGN_KEY]).stories] == ["S-1", "S-2"]


async def test_a_ledger_with_no_stashed_requirements_still_hands_the_design_on(
    tmp_path: Path,
) -> None:
    """A resumed run's `ledger.json` may carry no stashed requirements.

    It must degrade to an empty list, never raise: this is the accept path of a design the gate has
    already validated, and `escalate` would not even run — a raise out of a node loses the run at the
    moment a human is needed. The Developer then works from the design alone,
    which is a worse run and not a failed one.
    """
    led = _ledger(tmp_path)
    del led[REQUIREMENTS_KEY]

    result = await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    text = payload_of(result.results["design_gate"])

    # The payload is the note, so an empty brief costs it nothing — the note names the
    # `requirements/` directory either way; the design is on the ledger as on every accept.
    assert text.startswith(HANDOFF_NOTE_HEADING)
    assert "- `requirements/` — one file per requirement" in text
    assert led[DESIGN_KEY]["stories"][0]["id"] == "S-1"
    assert design_ready(_state(text), invocation_state={}) is True


async def test_the_refusal_payload_keeps_exactly_its_two_keys(tmp_path: Path) -> None:
    """`terminal._escalate_reason` reads `halt_reason`
    first and `detail` beside it, and `_halt_reason` finds the key on the payload's own first object —
    so the refusal is a flat two-key dict and a rejected design reaches `escalate`."""
    led = _ledger(tmp_path, ["R-1", "R-2"])
    result = await build_design_gate(led).invoke_async(
        design(story("S-1", reqs=["R-1"])).model_dump_json(), led
    )
    payload = json.loads(payload_of(result.results["design_gate"]))

    assert sorted(payload) == sorted([HALT_REASON_KEY, "detail"])
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert design_rejected(_state(payload), invocation_state={}) is True
    assert design_ready(_state(payload), invocation_state={}) is False


async def test_the_gate_leaves_a_clean_design_alone(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    assert led["review_time_verifications"] == {}
    assert led["story_ids"] == ["S-1"]


async def test_the_accept_path_writes_both_documents_into_both_roots(tmp_path: Path) -> None:
    """`design.md` is a customer deliverable and `design.json` is what the next gate joins on, so a
    run has to produce both — the document in the run directory *and* in the artifacts directory."""
    led = _ledger(tmp_path)
    subject = design(story("S-1"), markdown="# Design\n\n```mermaid\ngraph TD\n```\n")
    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    run_dir, artifacts = Path(led["run_dir"]), Path(led["artifacts_dir"])
    # Rendered by the gate from the fields, not the architect's bytes: the file
    # starts with the rendered title and carries the role's `markdown` as its Overview.
    document = (run_dir / "design.md").read_text(encoding="utf-8")
    assert document.startswith("# Design Document\n")
    assert subject.markdown.strip() in document
    assert (artifacts / "design.md").read_text(encoding="utf-8") == document
    assert json.loads((run_dir / "design.json").read_text())["stories"][0]["id"] == "S-1"


async def test_design_md_is_rendered_and_the_developer_payload_is_the_note(
    tmp_path: Path,
) -> None:
    """The document is derived, the hand-off is a note.

    `design.md` is `render_design(...)` of the design **as the architect wrote it**, in both roots — the
    deferred review-time item is stated there, because that document is never rewritten. The
    payload is the hand-off **note**. The *buildable* design — the trimmed test plans, the fields
    as written — goes to `ledger["design"]` and to `shared/stories/<id>.md`; the authored Overview goes
    to `shared/design/overview.md` and never into the payload. The gate's two exits are untouched
    by it.
    """
    led = _ledger(tmp_path)
    overview = "One service gains a read endpoint; nothing that exists changes shape."
    subject = design(
        story(
            "S-1",
            test_plan=[
                "Unit: a blank name is rejected.",
                "Boot the service and confirm the seeded count is unchanged.",
            ],
        ),
        markdown=overview,
    )
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    rendered = render_design(subject)
    run_dir, artifacts = Path(led["run_dir"]), Path(led["artifacts_dir"])
    assert (run_dir / "design.md").read_text(encoding="utf-8") == rendered
    assert (artifacts / "design.md").read_text(encoding="utf-8") == rendered
    assert rendered.startswith("# Design Document\n")
    assert "## Overview\n\n" + overview in rendered
    assert "### S-1: S-1" in rendered
    assert "Boot the service and confirm the seeded count is unchanged." in rendered

    text = payload_of(result.results["design_gate"])
    assert text.startswith(HANDOFF_NOTE_HEADING)
    assert overview not in text, "no authored Overview reaches the Developer"
    buildable, _ = defer_review_time_items(subject)
    assert led[DESIGN_KEY] == buildable.model_dump(
        mode="json"
    ), "the ledger holds the buildable design, every field as written"
    assert led[DESIGN_KEY]["stories"][0]["test_plan"] == ["Unit: a blank name is rejected."]
    page = (shared_dir(led) / story_path("S-1")).read_text(encoding="utf-8")
    assert "1. Unit: a blank name is rejected." in page
    assert "Boot the service" not in page, "the story page is the buildable story, like design.json"
    assert (shared_dir(led) / SHARED_PATHS.design_overview).read_text(encoding="utf-8") == (
        design_overview_page(buildable)
    )
    assert design_ready(_state(text), invocation_state={})
    # A short Overview is not a finding.
    assert not [e for e in read_trace(led) if e["phase"] == "overview_oversize"]


async def test_an_accepted_design_is_written_as_pages_and_handed_over_as_a_note(
    tmp_path: Path,
) -> None:
    """The design is files, the payload is a note.

    On accept the gate writes `shared/design/overview.md`, `design/blast_radius.md`, `design/guidance.md`
    (the Architect's record), `delivery.md` (the schedule it computes), one `stories/<id>.md`
    per story in the `# Title:` format and the `stories.md` index; stashes the *buildable* design
    under `ledger["design"]`; records one `shared_pages` event (count and files, no `exit`, after the
    exit event); and returns `shared_pages.handoff_note(...)` — verdict, guidance, file index and the
    two directory sentences. The note carries no story description and
    no JSON, and both predicates read it as accepted.
    """
    led = _ledger(tmp_path, ["R-1", "R-2"])
    first = story("S-1", reqs=["R-1"]).model_copy(
        update={"title": "Add the company registry", "description": "DESCRIPTION-S-1: create it."}
    )
    second = story("S-2", ["S-1"], reqs=["R-2", "R-1"]).model_copy(
        update={
            "title": "Stamp the company on a booking",
            "description": "DESCRIPTION-S-2: read the registry, write the booking.",
        }
    )
    subject = design(first, second, markdown="## Overview\n\nOVERVIEW: one registry, one stamp.\n")

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    text = payload_of(result.results["design_gate"])
    buildable, _ = defer_review_time_items(subject)
    schedule = delivery_schedule(subject)
    shared = shared_dir(led)

    # The pages: each is its renderer's output, so nothing here is authored twice.
    expected_pages = {
        SHARED_PATHS.design_overview: design_overview_page(buildable),
        SHARED_PATHS.blast_radius: blast_radius_page(buildable.blast_radius),
        SHARED_PATHS.design_guidance: guidance_page(buildable.guidance, "architect"),
        SHARED_PATHS.design_conventions: conventions_page(buildable),
        SHARED_PATHS.delivery: delivery_page(schedule),
        SHARED_PATHS.stories_index: stories_index(buildable),
        story_path("S-1"): story_page(
            buildable.stories[0], buildable.blast_radius, design=buildable
        ),
        story_path("S-2"): story_page(
            buildable.stories[1], buildable.blast_radius, design=buildable
        ),
    }
    for relative, expected in expected_pages.items():
        assert (shared / relative).read_text(encoding="utf-8") == expected, relative
    assert (shared / story_path("S-1")).read_text(encoding="utf-8").splitlines()[0] == (
        "# Title: Add the company registry"
    )
    assert (shared / story_path("S-2")).read_text(encoding="utf-8").splitlines()[0] == (
        "# Title: Stamp the company on a booking"
    )
    assert "| S-2 | Stamp the company on a booking |" in (
        shared / SHARED_PATHS.stories_index
    ).read_text(encoding="utf-8")
    assert "OVERVIEW: one registry, one stamp." in (
        shared / SHARED_PATHS.design_overview
    ).read_text(encoding="utf-8")

    # The stash: the buildable design, validated, beside the schedule and the backlog.
    assert led[DESIGN_KEY] == buildable.model_dump(mode="json")
    assert Design.model_validate(led[DESIGN_KEY]) == buildable
    assert led[DELIVERY_KEY] == schedule.as_dict()

    # The note: heading, verdict, guidance, the file index and the two directory sentences.
    assert text.startswith(HANDOFF_NOTE_HEADING)
    assert "**Verdict:** 2 stories accepted, R-1–R-2 covered" in text
    assert "## Guidance for you" in text and "## Files in the shared workspace" in text
    assert "delivery.md" in text.split("## Guidance for you")[1].split("## Files")[0]
    for relative in (
        SHARED_PATHS.design_overview,
        SHARED_PATHS.blast_radius,
        SHARED_PATHS.design_guidance,
        SHARED_PATHS.delivery,
        SHARED_PATHS.stories_index,
    ):
        assert f"- `{relative}` — " in text, relative
    assert "- `stories/` — one file per story; read `stories/S-1.md` when you need S-1" in text
    assert (
        "- `requirements/` — one file per requirement; read `requirements/R-1.md` when you need R-1"
        in text
    )
    # Short, and contents are never pasted: no description, no Overview, no JSON.
    assert "DESCRIPTION-S-1" not in text and "DESCRIPTION-S-2" not in text
    assert "OVERVIEW:" not in text
    assert extract_json_object(text) is None
    assert len(text) < 4_000
    assert design_ready(_state(text), invocation_state={}) is True
    assert design_rejected(_state(text), invocation_state={}) is False

    # The one event: count and files, no `exit`, after the exit event (which stays first).
    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    assert events[0]["phase"] == "exit"
    (pages,) = [e for e in events if e["phase"] == "shared_pages"]
    assert pages["count"] == len(expected_pages) == 8
    assert sorted(pages["files"]) == sorted(expected_pages)
    assert "exit" not in pages
    # The gate's other records are there beside the pages.
    assert (Path(led["run_dir"]) / "design.md").is_file()
    assert (Path(led["run_dir"]) / "DESIGN_BACKLOG.md").is_file()
    assert led["story_ids"] == ["S-1", "S-2"]


async def test_a_ledger_without_a_shared_directory_still_hands_over_the_note(
    tmp_path: Path,
) -> None:
    """A ledger without a `shared` key — a resumed run, a recorded run replayed in a test — gets no
    pages: they are skipped, never invented (`ledger.shared_dir`'s rule), and the gate
    accepts: the note is returned, the design is stashed, and the `shared_pages` event says `0` and why,
    so a reader of the trace can tell "skipped" from "wrote nothing"."""
    led = _ledger(tmp_path)
    del led["shared"]
    result = await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    text = payload_of(result.results["design_gate"])

    assert text.startswith(HANDOFF_NOTE_HEADING)
    assert design_ready(_state(text), invocation_state={}) is True
    assert led[DESIGN_KEY]["stories"][0]["id"] == "S-1"
    # `new_run` made the directory; the gate wrote nothing into it.
    assert not list((Path(led["run_dir"]) / "shared").rglob("*.md"))
    (pages,) = [e for e in read_trace(led) if e.get("phase") == "shared_pages"]
    assert pages["count"] == 0 and pages["files"] == []
    assert "shared" in pages["skipped"]


async def test_an_oversize_overview_is_a_trace_event_not_a_refusal(tmp_path: Path) -> None:
    """An Overview over `OVERVIEW_SOFT_LIMIT_CHARS` is reported — one `design_gate`/`overview_oversize`
    event with the size — and never refused: the design is accepted, `design.md` is written, the story
    ids are recorded. Like the `delivery` event, it follows the exit event, which stays the first
    `design_gate` event in the log."""
    led = _ledger(tmp_path)
    long = ("The design adds one read endpoint and moves nothing that exists. " * 200)[:8_000]
    assert len(long) == 8_000 > OVERVIEW_SOFT_LIMIT_CHARS
    subject = design(story("S-1"), markdown=long)
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    text = payload_of(result.results["design_gate"])
    assert design_ready(_state(text), invocation_state={}), "a finding is not a refusal"
    assert (Path(led["run_dir"]) / "design.md").is_file()
    assert led["story_ids"] == ["S-1"]
    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    assert events[0]["phase"] == "exit"
    (oversize,) = [e for e in events if e["phase"] == "overview_oversize"]
    assert oversize == {"node": "design_gate", "phase": "overview_oversize", "chars": 8_000}


async def test_verbosity_findings_are_recorded_and_never_refuse(tmp_path: Path) -> None:
    """A story field over its budget is
    *measured* — one `design_gate`/`verbosity` event and the findings on the ledger for `status.md` —
    and is never a refusal. One event either way, so `0` says "measured, none over"; the accept
    payload and this gate's exit are the same with findings and without."""
    terse = _ledger(tmp_path / "terse")
    clean = await build_design_gate(terse).invoke_async(
        design(story("S-1")).model_dump_json(), terse
    )

    events = [e for e in read_trace(terse) if e["node"] == "design_gate"]
    assert events[0]["phase"] == "exit", "the exit event stays the first event of this gate"
    (measured,) = [e for e in events if e["phase"] == VERBOSITY]
    assert measured == {"node": "design_gate", "phase": VERBOSITY, "findings": 0}
    assert terse[VERBOSITY_KEY] == []

    padded = _ledger(tmp_path / "padded")
    budget = FIELD_BUDGETS[Design.__name__]["test_plan"]
    item = (
        "Unit: a booking records the traveller's home company and not the train operator name. " * 2
    )
    assert len(item) > budget
    assert not review_time_items([item]), "the finding is the length, not a deferred item"
    subject = design(story("S-1", test_plan=[item]))
    flagged = await build_design_gate(padded).invoke_async(subject.model_dump_json(), padded)

    clean_text = payload_of(clean.results["design_gate"])
    flagged_text = payload_of(flagged.results["design_gate"])
    assert design_ready(_state(flagged_text), invocation_state={}), "a finding is not a refusal"
    # The accept payload is the note; the same heading and the same file index with
    # findings and without — the finding is in the trace and on the ledger, never in the hand-off.
    assert flagged_text.startswith(HANDOFF_NOTE_HEADING) and clean_text.startswith(
        HANDOFF_NOTE_HEADING
    )
    assert flagged_text.split("## Files in the shared workspace")[1] == (
        clean_text.split("## Files in the shared workspace")[1]
    )
    assert padded["story_ids"] == ["S-1"]
    (measured,) = [e for e in read_trace(padded) if e["phase"] == VERBOSITY]
    assert measured == {"node": "design_gate", "phase": VERBOSITY, "findings": 1}
    assert padded[VERBOSITY_KEY] == [
        {"path": "stories[S-1].test_plan[0]", "chars": len(item), "budget": budget}
    ]


async def test_design_gate_records_story_notes_overlap(tmp_path: Path) -> None:
    """On every accept the gate measures how many of
    the stories' backticked fragments the notes under `shared/design/notes/*.md` already hold — one
    `design_gate`/`overlap` event right after the `verbosity` event, `kind: story_notes`, and the report
    (per story included, plain dicts) appended to `ledger["overlap"]`. A ledger without `shared` has no
    notes to read: still measured, `total` is the fragments and `matched` 0. Never a refusal."""
    led = _ledger(tmp_path / "notes", ["R-1", "R-2"])
    write_shared(led, "design/notes/data-model.md", "Column `booking_home_company` on bookings.\n")
    write_shared(led, "design/notes/api.md", "Endpoint `POST /bookings` creates one.\n")
    cited = story("S-1", reqs=["R-1"]).model_copy(
        update={
            "description": "Adds `booking_home_company` and `traveller_ref` to the booking.",
            "test_plan": ["Unit: `POST /bookings` returns 201."],
        }
    )
    subject = design(cited, story("S-2", reqs=["R-2"]))
    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    phases = [e["phase"] for e in events]
    assert phases.index(OVERLAP) == phases.index(VERBOSITY) + 1, "right after the verbosity event"
    (recorded,) = [e for e in events if e["phase"] == OVERLAP]
    assert recorded == {
        "node": "design_gate",
        "phase": OVERLAP,
        "kind": "story_notes",
        "matched": 2,
        "total": 3,
        "share": 2 / 3,
        "ratio": None,
    }
    assert led[OVERLAP_KEY] == [
        {
            "kind": "story_notes",
            "matched": 2,
            "total": 3,
            "share": 2 / 3,
            "ratio": None,
            "per_story": [
                {"story_id": "S-1", "matched": 2, "total": 3, "share": 2 / 3, "ratio": None},
                {"story_id": "S-2", "matched": 0, "total": 0, "share": None, "ratio": None},
            ],
        }
    ]
    assert led["story_ids"] == ["S-1", "S-2"], "a measurement, never a refusal"

    bare = _ledger(tmp_path / "bare")
    del bare["shared"]
    bare[OVERLAP_KEY] = "not a list"
    await build_design_gate(bare).invoke_async(design(cited).model_dump_json(), bare)
    (recorded,) = [e for e in read_trace(bare) if e["phase"] == OVERLAP]
    assert recorded == {
        "node": "design_gate",
        "phase": OVERLAP,
        "kind": "story_notes",
        "matched": 0,
        "total": 3,
        "share": 0.0,
        "ratio": None,
    }, "no shared directory: no notes, still measured"
    assert [r["kind"] for r in bare[OVERLAP_KEY]] == ["story_notes"], "a non-list stash is replaced"


async def test_the_exit_event_carries_the_story_map_the_run_report_joins_on(tmp_path: Path) -> None:
    """`terminal.uncovered_requirements` widens a task's coverage through this map, so a story whose
    requirements are missing from it makes a covered requirement look uncovered."""
    led = _ledger(tmp_path, ["R-1", "R-2"])
    subject = design(story("S-1", reqs=["R-1"]), story("S-2", reqs=["R-2"]))
    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    event = next(e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "exit")
    assert event["stories"] == {"S-1": ["R-1"], "S-2": ["R-2"]}
    assert led["story_ids"] == ["S-1", "S-2"]


#
# The delivery contract: computed here, once, on
# the design as the architect wrote it, recorded once on the ledger, announced once
# in the trace — and never a reason to refuse.
#


async def test_the_accept_payload_carries_the_delivery_contract_as_its_third_key(
    tmp_path: Path,
) -> None:
    """The handover states its scope and build order where the Developer reads them, not only in a
    prompt: the contract is `shared/delivery.md`, named in the note, and the ledger copy is the one
    every consumer reads.

    Computed over the design *as the architect wrote it*: deferral trims a story's test plan and never
    adds, removes or reorders a story or a dependency, so the schedule of the buildable design and of
    the original are the same object — and the original is the one `design.md`'s reader can check the
    order against.
    """
    led = _ledger(tmp_path)
    subject = design(
        story("S-1"),
        story("S-2", ["S-1"]),
        story("S-3", ["S-1"]),
        story(
            "S-4",
            ["S-2", "S-3"],
            test_plan=["Unit: the two upstream rows join.", "Boot the service and check the join."],
        ),
    )
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    text = payload_of(result.results["design_gate"])

    # The contract is on the ledger and on the page `shared/delivery.md`, which the note names.
    schedule = delivery_schedule(subject)
    assert led[DELIVERY_KEY] == schedule.as_dict()
    assert led[DELIVERY_KEY]["scope"] == SCOPE_EVERY_STORY == "every story"
    assert led[DELIVERY_KEY]["order"] == ["S-1", "S-2", "S-3", "S-4"]
    assert led[DELIVERY_KEY]["waves"] == [["S-1"], ["S-2", "S-3"], ["S-4"]]
    assert led[DELIVERY_KEY]["findings"] == []
    assert "- `delivery.md` — " in text
    assert (shared_dir(led) / SHARED_PATHS.delivery).read_text(encoding="utf-8") == (
        delivery_page(schedule)
    )
    # Deferral did run — S-4 lost its booted-service item — and the schedule is untouched by it.
    assert Design.model_validate(led[DESIGN_KEY]).stories[3].test_plan == [
        "Unit: the two upstream rows join."
    ]
    # Both predicates read the payload as an accepted design.
    assert design_ready(_state(text), invocation_state={}) is True
    assert design_rejected(_state(text), invocation_state={}) is False


async def test_the_schedule_is_written_once_to_the_ledger_and_announced_once_in_the_trace(
    tmp_path: Path,
) -> None:
    """One computation, one record: `task_gate`, `run_report` and the harness read
    `ledger["delivery"]` and none recomputes it, so the ledger copy must be the schedule the gate
    computed and must survive the JSON round trip a resumed run puts it through."""
    led = _ledger(tmp_path)
    subject = design(story("S-1"), story("S-2", ["S-1"]), story("S-3", ["S-1"]))
    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    assert led[DELIVERY_KEY] == delivery_schedule(subject).as_dict()
    assert DeliverySchedule.from_dict(json.loads(json.dumps(led[DELIVERY_KEY]))) == (
        delivery_schedule(subject)
    )
    events = [e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "delivery"]
    assert events == [
        {
            "node": "design_gate",
            "phase": "delivery",
            "stories": 3,
            "waves": 2,
            "width": 2,
            "findings": 0,
        }
    ]
    # The exit event: exactly one, carrying the story map the report joins on.
    exits = [e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "exit"]
    assert len(exits) == 1, exits
    assert exits[0]["stories"] == {"S-1": ["R-1"], "S-2": ["R-1"], "S-3": ["R-1"]}


async def test_a_design_with_an_unknown_dependency_is_still_accepted_and_its_finding_is_counted(
    tmp_path: Path,
) -> None:
    """Never a halt. `depends_on` is an ordering claim nothing validates, on a design that
    has already been paid for; the three refusal reasons are traceability, deliverability and
    readability, and an unplaceable story is none of them. It goes last, the finding names it in the
    payload, and the trace counts it where a reader can see the layering could not decide."""
    led = _ledger(tmp_path)
    subject = design(story("S-1"), story("S-2", ["S-99"]), story("S-3", ["S-1"]))
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    text = payload_of(result.results["design_gate"])

    assert design_ready(_state(text), invocation_state={}) is True
    assert led[DELIVERY_KEY]["order"] == ["S-1", "S-3", "S-2"]
    assert led[DELIVERY_KEY]["waves"][-1] == ["S-2"]
    assert led[DELIVERY_KEY]["findings"] == [
        "S-2 depends on S-99, which the design does not declare"
    ]
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "delivery"
    )
    assert event["findings"] == 1
    assert (event["stories"], event["waves"], event["width"]) == (3, 3, 1)
    # A finding is not a refusal: the documents are written and the story ids recorded.
    assert (Path(led["run_dir"]) / "design.md").exists()
    assert led["story_ids"] == ["S-1", "S-2", "S-3"]


async def test_the_delivery_event_is_invisible_to_the_traceability_matrix(tmp_path: Path) -> None:
    """The `delivery` phase on this node does not disturb the consumers that read the field
    (`docs/architecture.md` -> `trace.jsonl`): `terminal._joins` keeps `phase == "exit"` only and then
    reads `stories` off the `design_gate` event as a *map*, while the delivery event carries `stories`
    as a *count* — so a join that stopped filtering would not miscount, it would raise on `dict(3)`.
    Driven end to end rather than asserted on the filter: with the `task_gate` exit event a run writes
    next, the matrix and the coverage it widens through the story map are unaffected.
    `recount_events` counts `model`/`tool` nodes only, and the `guidance` table keys on its own node.
    """
    led = _ledger(tmp_path, ["R-1", "R-2"])
    subject = design(story("S-1", reqs=["R-1"]), story("S-2", ["S-1"], reqs=["R-2"]))
    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    assert any(e["phase"] == "delivery" for e in read_trace(led) if e["node"] == "design_gate")
    # One task citing R-2 directly and S-1 by story: R-1 is covered *only* through the story map, so
    # an empty `uncovered_requirements` proves the map came from the exit event and nothing else.
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [{"id": "1", "title": "t", "requirement_ids": ["R-2"], "story_ids": ["S-1"]}],
        },
    )

    assert traceability_matrix(led) == [
        {
            "requirement_ids": ["R-2"],
            "task_id": "1",
            "title": "t",
            "story_ids": ["S-1"],
            "status": "planned",
        }
    ]
    assert uncovered_requirements(led) == []
    # A log holding only gate events moves no activity counter.
    assert recount_events(read_trace(led)) == {
        "tool_calls": 0,
        "tool_calls_attempted": 0,
        "denied_tool_calls": 0,
        "mcp_calls_executed": 0,
        "mcp_calls_failed": 0,
        "turns": 0,
    }
    assert [e["role"] for e in read_trace(led) if e["node"] == "guidance"] == ["architect_design"]


async def test_the_refusal_payload_still_keeps_exactly_its_two_keys(tmp_path: Path) -> None:
    """No schedule is computed for a design that was not accepted, so a resumed run cannot find a
    `ledger["delivery"]` describing a design the Developer never received — over all four ways in.
    The refusal payload keeps exactly its two keys.
    """
    led = _ledger(tmp_path, ["R-1", "R-2"])
    refusals = {
        "uncovered requirement": design(story("S-1", reqs=["R-1"])).model_dump_json(),
        "unknown citation": design(story("S-1", reqs=["R-1", "R-2", "R-9"])).model_dump_json(),
        "undeliverable test plan": design(
            story(
                "S-1",
                reqs=["R-1", "R-2"],
                test_plan=[
                    "git diff --name-only: every path is inside the ts-station-service repo."
                ],
            )
        ).model_dump_json(),
        "unreadable payload": "The design is, broadly, to add validation.",
    }
    for why, text in refusals.items():
        result = await build_design_gate(led).invoke_async(text, led)
        payload = json.loads(payload_of(result.results["design_gate"]))
        assert sorted(payload) == sorted([HALT_REASON_KEY, "detail"]), why
        assert DELIVERY_KEY not in payload, why
        assert design_rejected(_state(payload), invocation_state={}) is True, why
    assert DELIVERY_KEY not in led
    assert not [e for e in read_trace(led) if e.get("phase") == "delivery"]


async def test_the_accept_path_records_the_architects_guidance(tmp_path: Path) -> None:
    """Recorded, never fatal: whether the architect grounded its design in Lorekeeper guidance is a
    finding about the run, not a reason to refuse a design that traces and is buildable."""
    led = _ledger(tmp_path)
    await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    guidance = next(e for e in read_trace(led) if e["node"] == "guidance")
    assert guidance["role"] == "architect_design"
    assert guidance["artifact"] == "design.md"
    assert guidance["findings"] == []


async def test_a_bad_fallback_claim_is_a_finding_and_not_a_refusal(tmp_path: Path) -> None:
    """A role that mislabelled where its guidance came from has still very likely written a good
    design, and halting a paid run over a provenance field would trade the deliverable for the
    audit trail."""
    led = _ledger(tmp_path)
    subject = Design(
        markdown="# d",
        stories=[story("S-1")],
        guidance=GuidanceRecord(
            queries=["design guidance"],
            fallback_used=True,
            fallback_file="some/other/file.md",
            summary="used the checked-in guidelines",
        ),
        blast_radius=BLAST_RADIUS,
    )
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    event = next(e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "exit")
    assert event["guidance_findings"], "the mislabelled fallback is reported"


async def test_the_design_gate_records_the_architects_blast_radius(tmp_path: Path) -> None:
    """The gate layer of the mandatory blast-radius step, on `record_guidance`'s
    precedent: the architect's record is written to the trace by the gate, so it survives the run as a
    fact rather than as a sentence inside `design.md`, and the impacts are stashed where `task_gate`
    can compare the plan against them."""
    led = _ledger(tmp_path)
    radius = BlastRadius(
        changed=["x::A.b"],
        traced=["x::A.b#2:ab", "x::A"],
        impacts=[
            Impact(
                component="y::C.d",
                service="y",
                files=["y/c.py"],
                effect="reads the field the change drops",
                repaired_by="S-1",
            )
        ],
        summary="A.b changes; C.d in y breaks and S-1 repairs it",
    )
    subject = Design(markdown="# d", stories=[story("S-1")], guidance=GUIDANCE, blast_radius=radius)

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    # The node also carries the `consumers` event; the record is the exit one.
    events = [
        e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE and e.get("phase") == "exit"
    ]
    assert len(events) == 1, events
    event = events[0]
    assert event["phase"] == "exit"
    assert event["role"] == "architect_design"
    assert event["artifact"] == "design.md"
    assert event["changed"] == ["x::A.b"]
    assert event["traced"] == ["x::A.b#2:ab", "x::A"]
    assert event["impacts"] == [radius.impacts[0].model_dump()]
    assert event["summary"] == radius.summary
    assert event["findings"] == []
    assert led[DESIGN_IMPACTS_KEY] == [radius.impacts[0].model_dump()]
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == "exit"
    )
    assert exit_event["blast_radius_findings"] == []


async def test_a_refused_design_records_no_blast_radius(tmp_path: Path) -> None:
    """There is no record to write: an unparseable payload has no `Design` and so no `blast_radius`,
    and an event with empty lists would read as an architect who traced nothing."""
    led = _ledger(tmp_path)

    result = await build_design_gate(led).invoke_async("The design is to add validation.", led)

    payload = json.loads(payload_of(result.results["design_gate"]))
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert not [e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE]
    assert DESIGN_IMPACTS_KEY not in led


# The evidence finding. `IntegrationPoint.evidence`
# does not refuse a string that is not a Lorekeeper component id: the gate names every such point
# (`contracts.evidence_findings`) on its exit event, where `run_report` reads it back, and counts them
# in one `design_gate`/`evidence` event. Provenance reports; traceability halts.


async def test_evidence_findings_are_recorded_on_the_exit_event_and_the_trace_and_never_refuse(
    tmp_path: Path,
) -> None:
    """A design whose only defect is prose `evidence` passes with one finding — recorded twice: the
    list on the exit event, and one `evidence` event with the count, written after the exit and
    `delivery` events so those keep their places in the log. A clean design records the same event
    with `0` and an empty list, so a reader can tell "checked, none" from "never checked"."""
    led = _ledger(tmp_path)
    prose = "SeatServiceImpl.getLeftTicketOfInterval in ts-seat-service"
    cited = IntegrationPoint(service="s", api="a", direction="pull", evidence="s@main::m.f")
    asserted = IntegrationPoint(
        service="ts-seat-service", api="GET /seats", direction="pull", evidence=prose
    )
    subject = design(
        story("S-1"),
        UserStory(
            id="S-2",
            requirement_ids=["R-1"],
            title="S-2",
            description="d",
            integration_points=[cited, asserted],
            test_plan=["t"],
            measurable_done="m",
        ),
    )

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    text = payload_of(result.results["design_gate"])
    assert HALT_REASON_KEY not in text, "a finding is not a refusal"
    assert design_ready(_state(text), invocation_state={})
    assert (Path(led["run_dir"]) / "design.md").is_file()
    assert led["story_ids"] == ["S-1", "S-2"]
    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    assert [e["phase"] for e in events][:2] == ["exit", "delivery"]
    assert events[0]["evidence_findings"] == [f"S-2 / ts-seat-service GET /seats: {prose!r}"]
    (evidence,) = [e for e in events if e["phase"] == "evidence"]
    assert evidence == {"node": "design_gate", "phase": "evidence", "findings": 1}

    clean = _ledger(tmp_path / "clean")
    await build_design_gate(clean).invoke_async(design(story("S-1")).model_dump_json(), clean)
    events = [e for e in read_trace(clean) if e["node"] == "design_gate"]
    assert events[0]["evidence_findings"] == []
    (evidence,) = [e for e in events if e["phase"] == "evidence"]
    assert evidence == {"node": "design_gate", "phase": "evidence", "findings": 0}


async def test_an_uncovered_requirement_refuses_and_names_it(tmp_path: Path) -> None:
    """A requirement no story covers breaks the chain requirement -> story -> task the run is scored
    on, and there is no later reviewer to notice it: the Developer receives whatever this gate
    returns."""
    led = _ledger(tmp_path, ["R-1", "R-2"])
    result = await build_design_gate(led).invoke_async(
        design(story("S-1", reqs=["R-1"])).model_dump_json(), led
    )

    payload = json.loads(payload_of(result.results["design_gate"]))
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert "R-2" in payload["detail"]
    assert "traceability" in payload["detail"]
    assert "TraceabilityError" in payload["detail"]
    assert not (Path(led["run_dir"]) / "design.md").exists()
    # `phase` is deliberately not "exit": the exit event is the one the run report joins its rows on,
    # and a refusal has no stories to offer it.
    rejected = next(e for e in read_trace(led) if e["node"] == "design_gate")
    assert rejected["phase"] == "rejected"
    assert rejected[HALT_REASON_KEY] == DESIGN_REJECTED
    assert not [e for e in read_trace(led) if e.get("phase") == "exit"]


async def test_an_unknown_requirement_citation_refuses_and_names_it(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    result = await build_design_gate(led).invoke_async(
        design(story("S-1", reqs=["R-9"])).model_dump_json(), led
    )
    payload = json.loads(payload_of(result.results["design_gate"]))
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert "R-9" in payload["detail"]


async def test_an_undeliverable_test_plan_refuses_under_its_own_name(tmp_path: Path) -> None:
    """The exception's *name* is what reaches the human: `escalate` renders this detail as `HALT.md`'s
    "Why", and "UndeliverableTestPlan" tells a reader what to fix where "TraceabilityError" sends
    them looking for a missing requirement id."""
    led = _ledger(tmp_path)
    subject = design(
        story(
            "S-1",
            test_plan=[
                "git diff --name-only: every path starts inside the ts-station-service repository.",
                "Boot the service and confirm the seeded station count is unchanged.",
            ],
        )
    )
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["design_gate"]))
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert "UndeliverableTestPlan" in payload["detail"]
    assert "S-1" in payload["detail"]
    assert "no test a developer could write" in payload["detail"]


async def test_an_unreadable_payload_refuses_instead_of_raising(tmp_path: Path) -> None:
    """A raise out of a node aborts the graph with no `HALT.md` at the moment a human is needed, and
    an edge predicate cannot raise at all."""
    led = _ledger(tmp_path)
    for payload_text in (
        "The design is, broadly, to add validation.",
        '{"stories": []}',
        '{"stories": [{"id": "S-1"}]}',
    ):
        result = await build_design_gate(led).invoke_async(payload_text, led)
        payload = json.loads(payload_of(result.results["design_gate"]))
        assert payload[HALT_REASON_KEY] == DESIGN_REJECTED, payload_text


async def test_the_gate_never_raises_for_any_input(tmp_path: Path) -> None:
    """The whole contract of a deterministic gate, asserted over the input space it actually sees."""
    led = _ledger(tmp_path, ["R-1", "R-2"])
    inputs = [
        design(story("S-1", reqs=["R-1", "R-2"])).model_dump_json(),
        design(story("S-1", reqs=["R-1"])).model_dump_json(),
        design(story("S-1", reqs=["R-9", "R-1", "R-2"])).model_dump_json(),
        "",
        "{}",
        "not json at all",
        '{"stories": "not a list"}',
        json.dumps({"markdown": "# d", "stories": [{"id": "S-1"}], "guidance": None}),
    ]
    for payload_text in inputs:
        result = await build_design_gate(led).invoke_async(payload_text, led)
        assert result.status == Status.COMPLETED, payload_text


#
# Edge predicates: one function and its negation, so the pair cannot drift.
#


def test_design_ready_and_design_rejected_are_exact_negations() -> None:
    payloads: list[object] = [
        # The shape the gate returns on the accept path: the hand-off note,
        # markdown with no JSON in it. A payload the predicates did not recognise would route a good
        # design to `escalate`, or leave it unrouted, and the gate itself would look perfectly correct.
        handoff_note(
            source="design_gate",
            verdict="1 story accepted, R-1 covered",
            guidance="Build it.",
            files=[(SHARED_PATHS.delivery, "the delivery contract")],
            directories=[(SHARED_PATHS.stories_dir, "story", "S-1")],
        ),
        # The JSON shape: the design *and* the requirements — a recorded run's
        # `results` carries it, so the predicates read it.
        {
            DESIGN_KEY: design(story("S-1")).model_dump(mode="json"),
            REQUIREMENTS_KEY: [{"id": "R-1", "statement": "s", "acceptance_criteria": ["a"]}],
        },
        # The same wrapper on a ledger that carried no requirement text.
        {DESIGN_KEY: design(story("S-1")).model_dump(mode="json"), REQUIREMENTS_KEY: []},
        design(story("S-1")).model_dump_json(),
        {HALT_REASON_KEY: DESIGN_REJECTED, "detail": "no story covers R-2"},
        "the architect wrote prose instead of an artifact",
        "",
    ]
    for payload in payloads:
        state = _state(payload)
        kwargs: dict[str, dict[str, object]] = {"invocation_state": {}}
        traversable = [design_ready(state, **kwargs), design_rejected(state, **kwargs)]
        assert sum(traversable) == 1, (payload, traversable)


def test_an_unreadable_payload_counts_as_rejected() -> None:
    """The safe side: the run reaches `escalate` and a human, rather than handing the Developer a
    design nothing could read."""
    for payload in ("prose", "", "a {broken: payload"):
        assert design_rejected(_state(payload), invocation_state={}) is True


def test_a_missing_node_result_counts_as_rejected() -> None:
    """`_halt_reason` catches everything, including `latest_payload`'s `KeyError`: a predicate that
    raised would end the run at `Status.FAILED` with no `escalate` and no explanation."""
    assert design_rejected(SimpleNamespace(results={}), invocation_state={}) is True
    assert design_ready(SimpleNamespace(results={}), invocation_state={}) is False


def test_a_design_whose_markdown_quotes_a_halt_reason_is_still_ready() -> None:
    """`_halt_reason` reads the payload's own first object rather than scanning for the key anywhere:
    a design documenting the refusal contract must not refuse itself."""
    subject = design(
        story("S-1"),
        markdown='# Design\n\nThe gate returns `{"halt_reason": "design_rejected"}` on failure.\n',
    )
    assert design_ready(_state(subject.model_dump_json()), invocation_state={}) is True


def test_a_story_citing_an_ears_sub_clause_traces_to_its_requirement() -> None:
    """An EARS sub-clause traces here as it does in `task_gate`.

    The two roles read different
    steering files and are shown different examples, so there is no reason for them to agree on
    granularity - and a gate that accepts `1.4` from one role and refuses it from the other is a
    coin-flip. See `contracts.resolve_requirement_id`.
    """
    validate_traceability(design(story("S1", reqs=["1.4", "2.1"])), ["1", "2"])


def test_a_story_citing_a_sub_clause_of_a_missing_requirement_is_still_refused() -> None:
    with pytest.raises(TraceabilityError, match=r"cites unknown requirement 9\.1"):
        validate_traceability(design(story("S1", reqs=["9.1"])), ["1"])


#
# The same three exits under a design the Architect authored in segments. Nothing in
# this gate knows about segmentation — it parses a text payload and validates a `Design` — and that is
# exactly the claim worth a test rather than an assumption: `settings.segment_authoring` is **on by
# default**, so the design this gate receives on an ordinary run is one `assemble_design`
# built out of a sketch and N detail calls. If the assembled artifact could take a different exit from the
# single-response one, every assertion above would be describing a path production does not take.
#


def _assembled(*stories: UserStory, markdown: str = "## Overview\n\nOne service.\n") -> Design:
    """The same `Design`, authored the way `segment_authoring` authors it.

    The sketch is derived *from* the finished stories, so a caller writes one list and the fixture cannot
    drift into describing a design whose skeletons and stories disagree — `assemble_design` refuses that
    anyway, which is why deriving it here is safe rather than merely convenient. `DEFAULT_SEGMENT_BATCH`
    is the real cut, so a design of three stories is one batch and a design of four is two.
    """
    sketch = DesignSketch(
        markdown=markdown,
        stories=[
            StorySkeleton(
                id=item.id,
                title=item.title,
                requirement_ids=item.requirement_ids,
                depends_on=item.depends_on,
                intent=f"build {item.id}",
            )
            for item in stories
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    return assemble_design(sketch, batch(list(stories), DEFAULT_SEGMENT_BATCH))


async def test_an_assembled_design_takes_the_accept_exit_as_a_note(tmp_path: Path) -> None:
    """Four stories, so it was assembled from two detail calls, and the gate cannot tell.

    The accept payload is the note; the design is on `ledger["design"]`, the contract on
    `ledger["delivery"]` and in `shared/delivery.md`. Asserted here on an assembled design
    because that is what the Developer is handed on an ordinary run.
    """
    led = _ledger(tmp_path, ["R-1", "R-2"])
    stories = (
        story("S-1", reqs=["R-1"]),
        story("S-2", ["S-1"], reqs=["R-2"]),
        story("S-3", reqs=["R-1"]),
        story("S-4", ["S-3"], reqs=["R-2"]),
    )
    subject = _assembled(*stories)
    assert [s.id for s in subject.stories] == ["S-1", "S-2", "S-3", "S-4"], "skeleton order kept"

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    text = payload_of(result.results["design_gate"])
    assert design_ready(_state(text), invocation_state={}) is True
    assert text.startswith(HANDOFF_NOTE_HEADING)
    assert [s["id"] for s in led[DESIGN_KEY]["stories"]] == ["S-1", "S-2", "S-3", "S-4"]
    assert led[DELIVERY_KEY]["scope"] == SCOPE_EVERY_STORY
    assert (Path(led["run_dir"]) / "design.md").exists()
    # The event `run_report` joins its traceability rows on carries every assembled story.
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "exit"
    )
    assert list(exit_event["stories"]) == ["S-1", "S-2", "S-3", "S-4"]


async def test_an_assembled_design_with_an_uncovered_requirement_still_refuses(
    tmp_path: Path,
) -> None:
    """Traceability halts, and segmentation does not soften it.

    Worth its own test rather than trusting the accept path: the detail calls are what write the
    `requirement_ids`, so a coverage gap is the *most* likely way a segmented design goes wrong, and a
    gate that accepted it would let the gap through to a run nobody re-checks.
    """
    led = _ledger(tmp_path, ["R-1", "R-2"])
    subject = _assembled(story("S-1", reqs=["R-1"]))

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["design_gate"]))
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert "R-2" in payload["detail"]
    assert "TraceabilityError" in payload["detail"]
    assert design_rejected(_state(payload), invocation_state={}) is True
    rejected = next(e for e in read_trace(led) if e["node"] == "design_gate")
    assert rejected["phase"] == "rejected"


async def test_an_assembled_design_whose_test_plans_are_review_time_refuses_under_its_own_name(
    tmp_path: Path,
) -> None:
    """The deferral pass runs on an assembled design exactly as it does on a single-response one."""
    led = _ledger(tmp_path)
    subject = _assembled(
        story(
            "S-1",
            test_plan=[
                "git diff --name-only: every path starts inside the ts-station-service repository.",
            ],
        )
    )

    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["design_gate"]))
    assert payload[HALT_REASON_KEY] == DESIGN_REJECTED
    assert "UndeliverableTestPlan" in payload["detail"]
    assert "S-1" in payload["detail"]
