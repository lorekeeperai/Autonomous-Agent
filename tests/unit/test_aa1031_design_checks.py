"""The design checks: who may call a new entry point, the failure between two writes, and the
identifiers a story assumed counted against the deviations that correct them.

Two optional fields carry the facts (`IntegrationPoint.caller`, `UserStory.assumed`), the design
document shows them only when filled, the design gate leaves three kinds of finding standing and
refuses nothing for them, and the task gate records how many assumed identifiers a deviation
corrected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import Design, Deviation, IntegrationPoint, UserStory
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import design_checks
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_backlog import DESIGN_BACKLOG_DOCUMENT
from autonomous_agent.nodes.design_checks import (
    ASSUMED_DEVIATIONS_KEY,
    ENTRY_POINT_OPEN_TO_END_USER,
    ENTRY_POINT_WITHOUT_CALLER,
    FAILURE_WORDS,
    MULTI_WRITE_WITHOUT_FAILURE_CASE,
    STATE_CHANGE_WORDS,
    assumed_deviations,
    assumed_identifiers_line,
    design_check_findings,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.render import render_design
from autonomous_agent.nodes.segments import StoryDetails, StorySkeleton
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import HALT_REASON_KEY
from autonomous_agent.standing import standing_findings
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit import test_task_gate as task_gate_fixtures

RECORDED_DESIGN = (
    Path(__file__).parents[1]
    / "fixtures/recorded_run/run-sample-task-fixture/aa-runs/sample-task-x-1/design.json"
)
OLD_HEADER = ["| Service | API | Direction | Evidence |", "| --- | --- | --- | --- |"]


def _point(
    service: str = "orders", api: str = "OrderService.settle", **kw: Any
) -> IntegrationPoint:
    fields: dict[str, Any] = {
        "service": service,
        "api": api,
        "direction": "pull",
        "evidence": f"{service}@main::svc.f",
    }
    return IntegrationPoint(**(fields | kw))


def _story(sid: str = "S-1", **kw: Any) -> UserStory:
    fields: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R-1"],
        "title": sid,
        "description": "Adds a read of the order list.",
        "integration_points": [_point()],
        "test_plan": ["the list is returned"],
        "measurable_done": "the test passes",
    }
    return UserStory(**(fields | kw))


def _design(*stories: UserStory) -> Design:
    return design_gate_fixtures.design(*stories)


def _kinds(*stories: UserStory) -> list[str]:
    return [f.kind for f in design_check_findings(_design(*stories))]


# --- (1) the caller of an integration point -------------------------------------------------------


def test_a_point_names_who_may_call_it_and_a_recorded_point_still_loads() -> None:
    assert _point().caller == ""
    assert _point(caller="end user").caller == "end user"
    assert _point(caller=None).caller == ""
    recorded = {"service": "s", "api": "a", "direction": "push", "evidence": "s@main::m.f"}
    assert IntegrationPoint.model_validate(recorded).caller == ""
    described = IntegrationPoint.model_json_schema()["properties"]["caller"]["description"]
    for word in ("end user", "operator", "test only"):
        assert word in described


def test_the_caller_column_appears_when_any_point_of_the_design_fills_it() -> None:
    silent = _story("S-1")
    named = _story("S-2", integration_points=[_point(caller="billing-service")])

    text = render_design(_design(silent, named))

    assert "| Service | API | Direction | Evidence | Caller |" in text
    assert "| orders | OrderService.settle | pull | orders@main::svc.f | billing-service |" in text
    # A point of the same design that names none keeps its row width.
    assert "| orders | OrderService.settle | pull | orders@main::svc.f | — |" in text
    assert "Caller" not in render_design(_design(silent))


# --- (2) the identifiers a story assumed ----------------------------------------------------------


def test_a_story_lists_the_identifiers_it_assumed_and_a_recorded_story_still_loads() -> None:
    assert _story().assumed == []
    assert _story(assumed=None).assumed == []
    assert _story(assumed=["OrderRepository.findOpen"]).assumed == ["OrderRepository.findOpen"]
    assert UserStory.model_json_schema()["properties"]["assumed"]["description"]


def test_the_assumed_identifiers_are_rendered_under_the_story() -> None:
    story = _story(assumed=["OrderRepository.findOpen", "orders.settled"])

    text = render_design(_design(story))

    assert "**Assumed (not read):** `OrderRepository.findOpen`, `orders.settled`" in text
    assert "Assumed (not read)" not in render_design(_design(_story()))


def test_the_new_fields_reach_the_design_through_the_detail_call() -> None:
    """The detail call's story model inherits both fields and the assembly keeps them."""
    from autonomous_agent.nodes.segments import DesignSketch, assemble_design

    story = _story(
        assumed=["OrderRepository.findOpen"], integration_points=[_point(caller="operator")]
    )
    details = StoryDetails.model_validate({"stories": [story.model_dump()]})
    assert details.stories[0].assumed == ["OrderRepository.findOpen"]
    assert details.stories[0].integration_points[0].caller == "operator"
    schema = json.dumps(StoryDetails.model_json_schema())
    assert '"assumed"' in schema and '"caller"' in schema

    whole = _design(story)
    sketch = DesignSketch(
        markdown=whole.markdown,
        guidance=whole.guidance,
        blast_radius=whole.blast_radius,
        stories=[
            StorySkeleton(id="S-1", title="S-1", requirement_ids=["R-1"], intent="read the orders")
        ],
    )
    assembled = assemble_design(sketch, [details.stories])
    assert assembled.stories[0].assumed == ["OrderRepository.findOpen"]
    assert assembled.stories[0].integration_points[0].caller == "operator"


def test_a_design_that_fills_neither_field_renders_as_before() -> None:
    """On a recorded design the integration tables keep their four columns, row for row, and no
    line about assumed identifiers is added."""
    design = Design.model_validate(json.loads(RECORDED_DESIGN.read_text(encoding="utf-8")))
    assert design.stories

    text = render_design(design)

    assert "Caller" not in text and "Assumed (not read)" not in text
    sections = text.split("\n### ")[1:]
    assert len(sections) == len(design.stories)
    for story, section in zip(design.stories, sections, strict=True):
        between = section.split("**Integration points:**\n\n", 1)[1].split("\n\n**Writes under:**")[
            0
        ]
        if story.integration_points:
            assert between.splitlines()[:2] == OLD_HEADER
            assert len(between.splitlines()) == 2 + len(story.integration_points)
            assert all(line.count(" | ") == 3 for line in between.splitlines()[2:]), story.id
        else:
            assert between == "none"
        # The description is followed by the integration points, as before.
        assert f"{story.description.strip()}\n\n**Integration points:**" in section


# --- (3) the three findings -----------------------------------------------------------------------


def test_a_story_that_emits_a_route_and_names_no_caller_is_a_finding() -> None:
    opened = _story(emits=["POST /orders/{id}/settle"])
    named = _story(
        emits=["POST /orders/{id}/settle"], integration_points=[_point(caller="billing-service")]
    )

    found = design_check_findings(_design(opened))

    assert [f.kind for f in found] == [ENTRY_POINT_WITHOUT_CALLER]
    assert "S-1" in found[0].text and "POST /orders/{id}/settle" in found[0].text
    assert _kinds(named) == []
    # A name that is not a route opens nothing.
    assert _kinds(_story(emits=["OrderSettled"])) == []


def test_a_push_point_without_a_caller_is_a_finding() -> None:
    pushed = _story(integration_points=[_point(direction="push", api="POST /ledger/entries")])
    named = _story(
        integration_points=[_point(direction="push", api="POST /ledger/entries", caller="operator")]
    )

    found = design_check_findings(_design(pushed))

    assert [f.kind for f in found] == [ENTRY_POINT_WITHOUT_CALLER]
    assert "POST /ledger/entries" in found[0].text
    assert _kinds(named) == []
    assert _kinds(_story()) == [], "a pull point is no entry point"


def test_an_entry_point_open_to_the_end_user_that_changes_state_is_a_finding() -> None:
    by_api = _story(
        integration_points=[
            _point(direction="push", api="POST /orders/{id}/payment", caller="End User")
        ]
    )
    by_description = _story(
        description="Sets the order's STATUS to settled.",
        integration_points=[_point(direction="push", api="POST /orders/{id}", caller="end user")],
    )
    harmless = _story(
        description="Returns the statuses page.",
        integration_points=[_point(direction="push", api="GET /orders", caller="end user")],
    )
    by_service = _story(
        description="Moves money between accounts.",
        integration_points=[_point(direction="push", api="POST /transfer", caller="ledger")],
    )

    found = design_check_findings(_design(by_api))

    assert [f.kind for f in found] == [ENTRY_POINT_OPEN_TO_END_USER]
    assert "S-1" in found[0].text and "payment" in found[0].text
    assert _kinds(by_description) == [ENTRY_POINT_OPEN_TO_END_USER]
    assert _kinds(harmless) == [], "whole words only: `statuses` is not `status`"
    assert _kinds(by_service) == [], "a service caller is not the end user"
    assert {"money", "status", "payment", "ownership", "approval"} <= set(STATE_CHANGE_WORDS)


def _two_pushes(**kw: Any) -> UserStory:
    return _story(
        integration_points=[
            _point("orders", "POST /orders", direction="push", caller="billing-service"),
            _point("ledger", "POST /entries", direction="push", caller="billing-service"),
        ],
        **kw,
    )


def test_a_story_that_writes_to_two_services_without_a_failure_case_is_a_finding() -> None:
    found = design_check_findings(_design(_two_pushes()))

    assert [f.kind for f in found] == [MULTI_WRITE_WITHOUT_FAILURE_CASE]
    assert "S-1" in found[0].text and "orders" in found[0].text and "ledger" in found[0].text
    covered = _two_pushes(
        test_plan=["both are written", "the ledger is Unavailable: the order is not kept"]
    )
    assert _kinds(covered) == []
    for word in ("fail", "throw", "error", "unavailable", "timeout", "rollback", "undo"):
        assert word in FAILURE_WORDS
        assert _kinds(_two_pushes(test_plan=[f"the second write: {word}"])) == [], word
    assert _kinds(_two_pushes(test_plan=["a terror of a test"])) == [
        MULTI_WRITE_WITHOUT_FAILURE_CASE
    ], "whole words only"
    same_service = _story(
        integration_points=[
            _point("orders", "POST /a", direction="push", caller="operator"),
            _point("Orders", "POST /b", direction="push", caller="operator"),
        ]
    )
    assert _kinds(same_service) == [], "two writes to one service are one write target"


def test_a_story_that_writes_under_two_repositories_without_a_failure_case_is_a_finding() -> None:
    two = _story(writes_under=["orders-service/src/main/", "scratch/billing-service/src/main/"])
    one = _story(writes_under=["orders-service/src/main/", "orders-service/src/test/"])

    found = design_check_findings(_design(two))

    assert [f.kind for f in found] == [MULTI_WRITE_WITHOUT_FAILURE_CASE]
    assert "orders-service" in found[0].text and "scratch/billing-service" in found[0].text
    assert _kinds(one) == []
    assert _kinds(two.model_copy(update={"test_plan": ["the second write fails"]})) == []


def test_the_checks_never_raise() -> None:
    assert design_check_findings(None) == []  # type: ignore[arg-type]
    assert design_check_findings(object()) == []  # type: ignore[arg-type]


async def test_the_gate_leaves_the_findings_standing_and_refuses_nothing(tmp_path: Path) -> None:
    led = design_gate_fixtures._ledger(tmp_path)
    subject = _design(
        _two_pushes().model_copy(
            update={
                "integration_points": [
                    _point("orders", "POST /orders/{id}/payment", direction="push"),
                    _point("ledger", "POST /entries", direction="push", caller="end user"),
                ],
                "description": "Records the payment of an order.",
            }
        )
    )

    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    assert HALT_REASON_KEY not in led and DESIGN_KEY in led
    kinds = {
        ENTRY_POINT_WITHOUT_CALLER,
        ENTRY_POINT_OPEN_TO_END_USER,
        MULTI_WRITE_WITHOUT_FAILURE_CASE,
    }
    standing = [f for f in standing_findings(led) if f["kind"] in kinds]
    assert {f["kind"] for f in standing} == kinds
    assert {f["node"] for f in standing} == {"design_gate"}
    sentences = led[DELIVERY_KEY]["findings"]
    document = (Path(led["run_dir"]) / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    for kind in kinds:
        assert any(s.startswith(f"{kind}: ") for s in sentences), kind
        assert kind in document.split("## Findings", 1)[1], kind
    events = [
        e
        for e in read_trace(led)
        if e["node"] == "design_gate" and e.get("phase") == design_checks.PHASE
    ]
    assert len(events) == 1
    assert events[0]["counts"] == dict.fromkeys(sorted(kinds), 1)


async def test_a_design_with_nothing_to_find_records_zero_counts(tmp_path: Path) -> None:
    led = design_gate_fixtures._ledger(tmp_path)

    await build_design_gate(led).invoke_async(_design(_story()).model_dump_json(), led)

    events = [e for e in read_trace(led) if e.get("phase") == design_checks.PHASE]
    assert [e["counts"] for e in events] == [dict.fromkeys(sorted(design_checks.KINDS), 0)]
    assert not [f for f in standing_findings(led) if f["kind"] in design_checks.KINDS]
    assert not any(s.split(":")[0] in design_checks.KINDS for s in led[DELIVERY_KEY]["findings"])


# --- (4) assumed identifiers against the deviations -----------------------------------------------


def _deviation(design_said: str) -> Deviation:
    return Deviation(design_said=design_said, built="what the code holds", why="the body differs")


def test_the_assumed_identifiers_a_deviation_names_are_counted() -> None:
    design = _design(
        _story("S-1", assumed=["OrderRepository.findOpen", "orders.settled"]),
        _story("S-2", assumed=["Ledger.post"]),
    )
    deviations = [
        _deviation("S-1 description: `OrderRepository.findOpen` returns a page"),
        _deviation("S-1 test_plan[2]"),
        # Part of a longer name is another identifier.
        _deviation("S-2 description: `GeneralLedger.postAll`"),
    ]

    assert assumed_deviations(design, deviations) == {"assumed": 3, "corrected": 1}
    assert assumed_deviations(design, []) == {"assumed": 3, "corrected": 0}
    assert assumed_deviations(_design(_story()), deviations) == {"assumed": 0, "corrected": 0}
    assert assumed_deviations(None, deviations) == {"assumed": 0, "corrected": 0}
    # Two deviations about one identifier correct it once.
    twice = [_deviation("S-2: Ledger.post"), _deviation("S-2 description names Ledger.post")]
    assert assumed_deviations(design, twice) == {"assumed": 3, "corrected": 1}


def test_a_deviation_that_names_a_story_corrects_that_storys_identifiers_only() -> None:
    design = _design(
        _story("S-1", assumed=["Ledger.post"]),
        _story("S-2", assumed=["Ledger.post"]),
    )

    assert assumed_deviations(design, [_deviation("S-2 description: Ledger.post")]) == {
        "assumed": 2,
        "corrected": 1,
    }
    assert assumed_deviations(design, [_deviation("the design names Ledger.post")]) == {
        "assumed": 2,
        "corrected": 2,
    }


def test_the_status_page_line_prints_the_two_numbers() -> None:
    assert (
        assumed_identifiers_line({"assumed": 3, "corrected": 1})
        == "**Assumed identifiers:** 3 named, 1 corrected by a deviation"
    )
    assert assumed_identifiers_line({"assumed": 0, "corrected": 0}) == ""
    assert assumed_identifiers_line(None) == ""
    assert assumed_identifiers_line({"assumed": "x"}) == ""


def test_the_task_gate_records_the_count_on_the_ledger_and_in_the_trace(tmp_path: Path) -> None:
    led, settings = task_gate_fixtures._ledger(tmp_path, story_ids=["S-1"])
    design = _design(_story("S-1", assumed=["OrderRepository.findOpen", "orders.settled"]))
    led[DESIGN_KEY] = design.model_dump(mode="json")
    subject = task_gate_fixtures.plan(
        task_gate_fixtures.task("T-1", stories=["S-1"]),
        deviations=[_deviation("S-1 description: `orders.settled` is a queue")],
    )

    accepted = build_task_gate(led, settings).func(subject.model_dump_json(), led)

    assert HALT_REASON_KEY not in accepted
    assert led[ASSUMED_DEVIATIONS_KEY] == {"assumed": 2, "corrected": 1}
    events = [
        e
        for e in read_trace(led)
        if e["node"] == "task_gate" and e.get("phase") == "assumed_deviations"
    ]
    assert [(e["assumed"], e["corrected"]) for e in events] == [(2, 1)]
    assert read_trace(led)[-1]["phase"] == "exit", "the exit event stays the gate's last"


def test_a_task_gate_without_a_stashed_design_records_zeros(tmp_path: Path) -> None:
    led, settings = task_gate_fixtures._ledger(tmp_path, story_ids=["S-1"])
    subject = task_gate_fixtures.plan(task_gate_fixtures.task("T-1", stories=["S-1"]))

    build_task_gate(led, settings).func(subject.model_dump_json(), led)

    assert led[ASSUMED_DEVIATIONS_KEY] == {"assumed": 0, "corrected": 0}
