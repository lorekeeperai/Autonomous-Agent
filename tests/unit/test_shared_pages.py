"""`nodes/shared_pages.py`: the pages the gates write under `shared/`, and the two notes.

A pure leaf: every function here takes a contract model and returns markdown, so the tests pin formats and
nothing else. The story page is pinned against an example story, S-9: the
`# Title:` heading, the description verbatim — per-service `###` subsections and a mermaid block included —
then the fixed heading order. The hand-off note is pinned under 4,000 characters for a design of 15 stories
over 14 requirements.
"""

from __future__ import annotations

import re
from typing import Any

from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Impact,
    IntegrationPoint,
    Requirement,
    RequirementSet,
    UserStory,
)
from autonomous_agent.nodes.delivery import DeliverySchedule, delivery_schedule
from autonomous_agent.nodes.shared_pages import (
    SHARED_PATHS,
    SharedPaths,
    blast_radius_page,
    delivery_page,
    design_overview_page,
    guidance_page,
    handoff_note,
    requirement_page,
    requirement_path,
    requirements_index,
    stories_index,
    story_note,
    story_page,
    story_path,
)

# --- fixtures ------------------------------------------------------------------------------------

STORY_HEADINGS = [
    "## Description",
    "## Requirement IDs",
    "## Depends On",
    "## Integration Points",
    "## Shared Conventions",  # owner / consumer rows
    "## Test Plan",
    "## Measurable Done",
    "## Priority and Effort",
    "## Writes Under",
    "## Blast Radius Impacts",
]

REQUIREMENT_HEADINGS = [
    "## Input",
    "## Logic",
    "## Measurable output",
    "## Acceptance criteria",
    "## Existing surfaces",
    "## Assumption",
    # The ask's looked-up terms, last.
    "## Scope terms",
]

S9_TITLE = "Payments, refunds and fare differences attributed to the operating company"
S9_DESCRIPTION = """### ts-inside-payment-service

- Entities: add `String companyId` and `@Transient String companyName` to `Payment` and `Money`.
- Helper `InsidePaymentServiceImpl.fetchOrder(String orderId, String tripId, HttpHeaders) -> Order`:
  tripId starting G/D → `GET orderservice/order/{orderId}`, else `GET orderOtherService/orderOther/{orderId}`.
- Replace `drawBack(userId, money, headers)` with `drawBack(userId, money, orderId, headers)`; callers
  `cancel.drawbackMoney` and `rebook.drawBackMoney` migrate in S-10.

### ts-payment-service

- add `companyId` to `entity.Payment`; `PaymentServiceImpl.query(headers)`: ROLE_ADMIN → filter to the
  acting company | ROLE_PLATFORM → all.

```mermaid
flowchart LR
  P[pay / payDifference / drawBack] --> F[fetchOrder]
  F -->|miss| N[404 Order Not Found, nothing saved]
  F -->|order| S[save Payment/Money companyId=order.companyId]
```"""

ORDER_ROUTE = "ts-order-service@master::route:GET:/api/v1/orderservice/order/{orderId}"
PAYMENT_ROUTE = "ts-payment-service@master::route:POST:/api/v1/paymentservice/payment"
DRAWBACK_ROUTE = (
    "ts-inside-payment-service@master::route:GET:/api/v1/inside_pay_service/inside_payment/"
    "drawback/{userId}/{money}"
)
CANCEL_CALLER = "ts-cancel-service@master::cancel.service.CancelServiceImpl.drawbackMoney#2:9ab1c0"
REBOOK_CALLER = "ts-rebook-service@master::rebook.service.RebookServiceImpl.drawBackMoney#3:613c61"


def _guidance(**kw: Any) -> GuidanceRecord:
    base: dict[str, Any] = {
        "queries": ["how to write a design document", "multi-company conventions"],
        "sources": [],
        "fallback_used": True,
        "fallback_file": "autonomous_agent/guidance/steering/design.md",
        "summary": "No organisational guidance in Lorekeeper; the steering file was used.",
    }
    base.update(kw)
    return GuidanceRecord(**base)


def _requirement(rid: str, statement: str, **kw: Any) -> Requirement:
    base: dict[str, Any] = {
        "id": rid,
        "statement": statement,
        "input": "an order id and the caller's JWT",
        "logic": "resolve the operating company from the order and stamp it on the payment",
        "measurable_output": "every payment row carries the company that operated the trip",
        "acceptance_criteria": [
            "WHEN a payment is made for a known order THE Service SHALL store the order's company",
            "IF the order is unknown THEN THE Service SHALL refuse the payment with 404",
        ],
        "existing_surfaces": [ORDER_ROUTE, PAYMENT_ROUTE],
        "assumption": None,
    }
    base.update(kw)
    return Requirement(**base)


def _requirement_set(*requirements: Requirement) -> RequirementSet:
    return RequirementSet(
        status="validated",
        requirements=list(requirements),
        markdown="Attribute money to the company that operated the trip.",
        guidance=_guidance(fallback_file="autonomous_agent/guidance/steering/requirements.md"),
    )


def _story(sid: str, title: str, **kw: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": title,
        "description": f"Story {sid}: one service, one change.",
        "depends_on": [],
        "integration_points": [],
        "test_plan": ["the new route answers 200", "the old route answers 404"],
        "measurable_done": "every test in the plan passes",
        "writes_under": [],
    }
    base.update(kw)
    return UserStory(**base)


def s9() -> UserStory:
    """The example story, S-9."""
    return _story(
        "S-9",
        S9_TITLE,
        requirement_ids=["R7", "R12", "R14"],
        description=S9_DESCRIPTION,
        depends_on=["S-1", "S-2", "S-7"],
        integration_points=[
            IntegrationPoint(
                service="ts-order-service",
                api="GET /api/v1/orderservice/order/{orderId} → Order.companyId",
                direction="pull",
                evidence=ORDER_ROUTE,
            ),
            IntegrationPoint(
                service="ts-payment-service",
                api="POST /api/v1/paymentservice/payment with companyId",
                direction="push",
                evidence=PAYMENT_ROUTE,
            ),
        ],
        test_plan=[
            "`pay` with the order GET returning status 0 throws PaymentRefused(404)",
            "`pay` saves a Payment whose companyId equals the fetched order's companyId",
            "`drawBack` with an unknown orderId saves nothing",
        ],
        measurable_done="all three tests pass and the two-segment drawback route answers 404",
        priority="P1",
        effort="~3h",
        writes_under=[
            "ts-inside-payment-service/src/main/java/inside_payment/",
            "ts-payment-service/src/main/java/com/trainticket/entity/Payment.java",
        ],
    )


def s9_radius() -> BlastRadius:
    """A radius with two impacts S-9 repairs and one S-10 repairs, so the filter is visible."""
    return BlastRadius(
        changed=[DRAWBACK_ROUTE],
        traced=[DRAWBACK_ROUTE],
        impacts=[
            Impact(
                component=CANCEL_CALLER,
                service="ts-cancel-service",
                files=["ts-cancel-service/src/main/java/cancel/service/CancelServiceImpl.java"],
                effect="Calls the two-segment drawback route, which S-9 deletes.",
                repaired_by="S-10",
            ),
            Impact(
                component=REBOOK_CALLER,
                service="ts-rebook-service",
                files=[],
                effect="Reads `Payment` without `companyId`; the entity gains the field here.",
                repaired_by="S-9",
            ),
            Impact(
                component=PAYMENT_ROUTE,
                service="ts-payment-service",
                files=["ts-payment-service/src/main/java/com/trainticket/entity/Payment.java"],
                effect="The POST body gains `companyId`; the entity must accept it.",
                repaired_by="S-9",
            ),
        ],
        summary="The drawback route changes shape; two callers and the payment entity are repaired.",
    )


def _design(*stories: UserStory, radius: BlastRadius | None = None) -> Design:
    return Design(
        markdown="## Overview\n\nEvery money movement is attributed to the operating company.\n",
        stories=list(stories),
        guidance=_guidance(),
        blast_radius=radius or BlastRadius(summary="purely additive: nothing existing changes"),
    )


def _fifteen_stories() -> list[UserStory]:
    """Fifteen stories over R1–R14, a chain of dependencies, S-9 among them."""
    stories: list[UserStory] = []
    for n in range(1, 16):
        if n == 9:
            stories.append(s9())
            continue
        stories.append(
            _story(
                f"S-{n}",
                f"Story {n} with a title long enough to look like a real one, service {n}",
                requirement_ids=[f"R{1 + (n % 14)}"],
                depends_on=[f"S-{n - 1}"] if n > 1 else [],
                description=f"### ts-service-{n}\n\n- change {n}\n- test {n}\n" * 4,
            )
        )
    return stories


def _headings(page: str) -> list[str]:
    """The `## ` headings of a page, in order — `###` and deeper do not match."""
    return re.findall(r"^## .*$", page, flags=re.MULTILINE)


# --- the layout ----------------------------------------------------------------------------------


def test_the_layout_is_fixed_and_the_paths_are_run_relative() -> None:
    assert isinstance(SHARED_PATHS, SharedPaths)
    assert SHARED_PATHS.requirements_index == "requirements.md"
    assert SHARED_PATHS.requirements_dir == "requirements/"
    assert SHARED_PATHS.guidance_dir == "guidance/"
    assert SHARED_PATHS.design_overview == "design/overview.md"
    assert SHARED_PATHS.blast_radius == "design/blast_radius.md"
    assert SHARED_PATHS.design_guidance == "design/guidance.md"
    assert SHARED_PATHS.delivery == "delivery.md"
    assert SHARED_PATHS.stories_index == "stories.md"
    assert SHARED_PATHS.stories_dir == "stories/"
    assert requirement_path("R7") == "requirements/R7.md"
    assert story_path("S-9") == "stories/S-9.md"
    # A frozen layout: nothing moves these names at runtime.
    try:
        SHARED_PATHS.delivery = "elsewhere.md"  # type: ignore[misc]
    except AttributeError:
        pass
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("SHARED_PATHS must be frozen")


# --- the story page ------------------------------------------------------------------------------


def test_the_story_page_follows_the_requested_format() -> None:
    story = s9()
    page = story_page(story, s9_radius())

    # The `# Title:` form is the first line, then the nine headings in exactly this order.
    assert page.splitlines()[0] == f"# Title: {S9_TITLE}"
    assert _headings(page) == STORY_HEADINGS
    # The description is verbatim: the per-service subsections and the mermaid block included.
    assert S9_DESCRIPTION in page
    assert "### ts-inside-payment-service" in page and "```mermaid" in page
    description_start = page.index("## Description")
    assert page.index(S9_DESCRIPTION) > description_start
    assert page.index(S9_DESCRIPTION) < page.index("## Requirement IDs")
    # Requirement ids and dependencies are bullets, one id each.
    ids_section = page[page.index("## Requirement IDs") : page.index("## Depends On")]
    assert ids_section.splitlines()[2:5] == ["- R7", "- R12", "- R14"]
    deps_section = page[page.index("## Depends On") : page.index("## Integration Points")]
    assert deps_section.splitlines()[2:5] == ["- S-1", "- S-2", "- S-7"]
    # Integration points as the four-column table, evidence verbatim.
    points = page[page.index("## Integration Points") : page.index("## Test Plan")]
    assert "| Service | API | Direction | Evidence |" in points
    assert (
        f"| ts-order-service | GET /api/v1/orderservice/order/{{orderId}} → Order.companyId | pull | {ORDER_ROUTE} |"
        in points
    )
    # The test plan is numbered, measurable done and the ranking are carried, writes_under is bulleted.
    plan = page[page.index("## Test Plan") : page.index("## Measurable Done")]
    assert "1. `pay` with the order GET returning status 0 throws PaymentRefused(404)" in plan
    assert "3. `drawBack` with an unknown orderId saves nothing" in plan
    assert "all three tests pass and the two-segment drawback route answers 404" in page
    assert "**Priority:** P1 · **Effort:** ~3h" in page
    writes = page[page.index("## Writes Under") : page.index("## Blast Radius Impacts")]
    assert "- ts-inside-payment-service/src/main/java/inside_payment/" in writes
    # Only the impacts this story repairs, as component / service / effect; S-10's is not here.
    impacts = page[page.index("## Blast Radius Impacts") :]
    assert "| Component | Service | Effect |" in impacts
    assert REBOOK_CALLER in impacts and PAYMENT_ROUTE in impacts
    assert CANCEL_CALLER not in impacts
    assert "S-10" not in impacts


def test_the_story_page_writes_none_for_what_a_story_did_not_declare() -> None:
    bare = _story("S-1", "A bare story")
    page = story_page(bare, BlastRadius(summary="purely additive"))
    assert _headings(page) == STORY_HEADINGS
    deps = page[page.index("## Depends On") : page.index("## Integration Points")]
    assert deps.splitlines()[2] == "- none"
    points = page[page.index("## Integration Points") : page.index("## Test Plan")]
    assert points.splitlines()[2] == "none"
    writes = page[page.index("## Writes Under") : page.index("## Blast Radius Impacts")]
    assert writes.splitlines()[2] == "- none"
    impacts = page[page.index("## Blast Radius Impacts") :]
    assert impacts.splitlines()[2] == "- none"
    assert "**Priority:** P1 · **Effort:** none" in page
    # A radius is optional to the renderer; without one the section still reads `none`.
    assert story_page(bare, None).endswith("## Blast Radius Impacts\n\n- none\n")


# --- the hand-off note ---------------------------------------------------------------------------


def test_the_handoff_note_lists_files_and_directories() -> None:
    stories = _fifteen_stories()
    requirements = [_requirement(f"R{n}", f"The system shall do thing {n}.") for n in range(1, 15)]
    assert len(stories) == 15 and len(requirements) == 14
    note = handoff_note(
        source="design_gate",
        verdict=f"accepted — {len(stories)} stories over {len(requirements)} requirements",
        guidance=[
            "Build every story in the order delivery.md gives.",
            "Trace the blast radius at file level before changing existing code.",
            "Read a story's page before planning its tasks; do not plan from this note alone.",
        ],
        files=[
            (SHARED_PATHS.design_overview, "the Architect's Overview"),
            (SHARED_PATHS.blast_radius, "the design's blast radius: changed, traced, impacts"),
            (SHARED_PATHS.design_guidance, "the Architect's guidance record"),
            (SHARED_PATHS.delivery, "the delivery contract: scope, build order, waves"),
            (SHARED_PATHS.stories_index, "the story index: id, title, priority, requirements"),
            (SHARED_PATHS.requirements_index, "the requirement index"),
        ],
        directories=[
            (SHARED_PATHS.stories_dir, "story", "S-7"),
            (SHARED_PATHS.requirements_dir, "requirement", "R7"),
        ],
    )
    lines = note.splitlines()
    assert lines[0] == "# Hand-off from design_gate"
    assert "**Verdict:** accepted — 15 stories over 14 requirements" in note
    assert _headings(note) == ["## Guidance for you", "## Files in the shared workspace"]
    assert "Build every story in the order delivery.md gives." in note
    # One bullet per file: the path in backticks, then what it holds.
    assert "- `design/overview.md` — the Architect's Overview" in note
    assert "- `delivery.md` — the delivery contract: scope, build order, waves" in note
    # One bullet per directory, in sentence form with the example id.
    assert "- `stories/` — one file per story; read `stories/S-7.md` when you need S-7" in note
    assert (
        "- `requirements/` — one file per requirement; read `requirements/R7.md` when you need R7"
        in note
    )
    # Short, and it carries no story text.
    assert len(note) < 4_000
    assert S9_DESCRIPTION not in note
    assert "### ts-service-3" not in note
    # A directory without an example id still says how a page is named.
    plain = handoff_note(
        source="req_gate",
        verdict="validated",
        guidance="One sentence.",
        files=[],
        directories=[(SHARED_PATHS.requirements_dir, "requirement")],
    )
    assert (
        "- `requirements/` — one file per requirement; read `requirements/<id>.md` when you need <id>"
        in plain
    )
    # A single sentence passed as a string is one bullet, not one bullet per character.
    assert "- One sentence." in plain
    assert "- O\n" not in plain


# --- the requirement page and the index ----------------------------------------------------------


def test_requirement_and_index_pages() -> None:
    r7 = _requirement(
        "R7",
        "Every payment, refund and fare difference is attributed to the operating company.",
        assumption="The order's companyId is authoritative for the money it moves.",
    )
    r12 = _requirement(
        "R12",
        "An unknown order refuses the payment.",
        acceptance_criteria=["IF the order is unknown THEN THE Service SHALL answer 404"],
        existing_surfaces=[],
    )
    page = requirement_page(r7)
    assert page.splitlines()[0] == (
        "# R7: Every payment, refund and fare difference is attributed to the operating company."
    )
    assert _headings(page) == REQUIREMENT_HEADINGS
    assert "an order id and the caller's JWT" in page
    # Criteria numbered as `<id>.<n>`, the granularity a Developer cites.
    criteria = page[page.index("## Acceptance criteria") : page.index("## Existing surfaces")]
    assert criteria.splitlines()[2].startswith("1. **R7.1** WHEN a payment is made")
    assert criteria.splitlines()[3].startswith("2. **R7.2** IF the order is unknown")
    surfaces = page[page.index("## Existing surfaces") : page.index("## Assumption")]
    assert f"- {ORDER_ROUTE}" in surfaces and f"- {PAYMENT_ROUTE}" in surfaces
    assumption = page[page.index("## Assumption") : page.index("## Scope terms")]
    assert assumption.rstrip().endswith(
        "The order's companyId is authoritative for the money it moves."
    )
    assert page.rstrip().endswith("## Scope terms\n\nnone"), "no term declared reads `none`"
    # What was not declared reads `none`, so the heading set is the same on every page.
    bare = requirement_page(r12)
    assert _headings(bare) == REQUIREMENT_HEADINGS
    assert "## Assumption\n\nnone\n" in bare
    assert bare.rstrip().endswith("## Scope terms\n\nnone")
    assert "## Existing surfaces\n\nnone\n" in bare

    index = requirements_index(_requirement_set(r7, r12))
    assert index.splitlines()[0] == "# Requirements"
    assert "| ID | Statement | Criteria | Existing surfaces | Page |" in index
    assert (
        "| R7 | Every payment, refund and fare difference is attributed to the operating company. "
        f"| 2 | {ORDER_ROUTE}, {PAYMENT_ROUTE} | [requirements/R7.md](requirements/R7.md) |"
    ) in index
    assert (
        "| R12 | An unknown order refuses the payment. | 1 | none | [requirements/R12.md](requirements/R12.md) |"
        in index
    )
    assert "read `requirements/R7.md` when you need R7" in index


# --- guidance, overview, blast radius ------------------------------------------------------------


def test_guidance_overview_and_blast_radius_pages() -> None:
    record = _guidance(
        fallback_used=False,
        sources=["Confluence: Payments conventions", "ts-common@master::README"],
        summary="Money is always stamped with the operating company.",
    )
    guidance = guidance_page(record, "business")
    assert guidance.splitlines()[0] == "# Guidance: business"
    assert "how to write a design document" in guidance
    assert "- Confluence: Payments conventions" in guidance
    assert "**Fallback:** not used" in guidance
    assert "**Summary:** Money is always stamped with the operating company." in guidance
    fallback = guidance_page(_guidance(), "architect")
    assert "**Fallback:** used — `autonomous_agent/guidance/steering/design.md`" in fallback

    # The radius names S-10 as a repairer, and `Design` refuses a repairer it does not hold.
    design = _design(s9(), _story("S-10", "Migrate the drawback callers"), radius=s9_radius())
    overview = design_overview_page(design)
    assert overview.splitlines()[0] == "# Design overview"
    assert "Every money movement is attributed to the operating company." in overview
    assert "`stories.md`" in overview and "`design/blast_radius.md`" in overview

    radius = blast_radius_page(s9_radius())
    assert radius.splitlines()[0] == "# Blast radius"
    assert radius.count("# Blast radius") == 1
    assert f"- {DRAWBACK_ROUTE}" in radius
    assert "| Component | Service | Files | Effect | Repaired by (story) |" in radius
    assert CANCEL_CALLER in radius and "S-10" in radius
    assert "**Summary:** The drawback route changes shape" in radius


# --- delivery ------------------------------------------------------------------------------------


def test_the_delivery_page_states_scope_order_and_waves() -> None:
    design = _design(
        _story("S-1", "first"),
        _story("S-2", "second"),
        _story("S-3", "third", depends_on=["S-1", "S-2"]),
        _story("S-4", "fourth", depends_on=["S-3"]),
    )
    page = delivery_page(delivery_schedule(design))
    assert page.splitlines()[0] == "# Delivery"
    assert "**Scope:** every story" in page
    assert _headings(page) == ["## Order", "## Waves"]
    order = page[page.index("## Order") : page.index("## Waves")]
    assert order.splitlines()[2:6] == ["1. S-1", "2. S-2", "3. S-3", "4. S-4"]
    waves = page[page.index("## Waves") :]
    assert "| Wave | Stories |" in waves
    assert "| 1 | S-1, S-2 |" in waves and "| 2 | S-3 |" in waves and "| 3 | S-4 |" in waves
    # A schedule with findings carries them; an empty one still renders.
    with_findings = delivery_page(
        DeliverySchedule(
            order=["S-1"], waves=[["S-1"]], findings=["S-1 depends on S-9, undeclared"]
        )
    )
    assert _headings(with_findings) == ["## Order", "## Waves", "## Findings"]
    assert "- S-1 depends on S-9, undeclared" in with_findings
    assert "## Order\n\nnone" in delivery_page(DeliverySchedule())


# --- the stories index ---------------------------------------------------------------------------


def test_the_stories_index_lists_every_story() -> None:
    stories = _fifteen_stories()
    index = stories_index(_design(*stories, radius=s9_radius()))
    assert index.splitlines()[0] == "# Stories"
    assert "| ID | Title | Priority | Requirements | Depends on | Page |" in index
    for story in stories:
        assert f"| {story.id} |" in index
        assert f"[{story_path(story.id)}]({story_path(story.id)})" in index
    assert (
        f"| S-9 | {S9_TITLE} | P1 | R7, R12, R14 | S-1, S-2, S-7 | [stories/S-9.md](stories/S-9.md) |"
        in index
    )
    assert "| S-1 | " in index and "| none | [stories/S-1.md]" in index
    assert "read `stories/S-1.md` when you need S-1" in index
    # An index, not a copy: no description reaches it.
    assert "### ts-inside-payment-service" not in index


# --- the story note ------------------------------------------------------------------------------


def test_the_story_note_names_its_pages_and_no_other_story() -> None:
    note = story_note(
        s9(),
        ["R7", "R12", "R14"],
        ["Plan only this story; its dependencies are built or building.", "Cite R-ids as written."],
    )
    assert note.splitlines()[0] == f"# Hand-off for story S-9: {S9_TITLE}"
    assert "`shared_read`" in note and "before planning" in note
    for path in (
        "stories/S-9.md",
        "requirements/R7.md",
        "requirements/R12.md",
        "requirements/R14.md",
        "design/blast_radius.md",
        "design/guidance.md",
    ):
        assert f"- `{path}` — " in note, path
    # The whole run's delivery page is not a read before planning one story.
    assert "delivery.md" not in note
    assert _headings(note) == ["## Read these first", "## Guidance for you"]
    assert "- Plan only this story; its dependencies are built or building." in note
    # The note points at the page; it does not carry the story's text or any sibling's.
    assert S9_DESCRIPTION not in note
    assert "stories/S-1.md" not in note and "stories/S-10.md" not in note
    assert len(note) < 2_000
    # Cited ids are listed once each, in citation order.
    twice = story_note(s9(), ["R12", "R7", "R12"], [])
    assert twice.count("requirements/R12.md") == 1
    assert twice.index("requirements/R12.md") < twice.index("requirements/R7.md")


#: The page of a requirement that names no producer, byte for byte.
PAGE_WITHOUT_PRODUCERS = (
    "# R3: A customer moves an order to another delivery day.\n\n"
    "## Input\n\nan order id and the caller's JWT\n\n"
    "## Logic\n\nresolve the operating company from the order and stamp it on the payment\n\n"
    "## Measurable output\n\nevery payment row carries the company that operated the trip\n\n"
    "## Acceptance criteria\n\n1. **R3.1** WHEN the day is free THE Service SHALL move the order\n\n"
    "## Existing surfaces\n\nnone\n\n"
    "## Assumption\n\nnone\n\n"
    "## Scope terms\n\nnone\n"
)


def _moving(**kw: Any) -> Requirement:
    return _requirement(
        "R3",
        "A customer moves an order to another delivery day.",
        existing_surfaces=[],
        acceptance_criteria=["WHEN the day is free THE Service SHALL move the order"],
        **kw,
    )


def test_a_requirement_without_producers_renders_the_page_it_always_did() -> None:
    assert requirement_page(_moving()) == PAGE_WITHOUT_PRODUCERS
    assert requirement_page(_moving(producers=[])) == PAGE_WITHOUT_PRODUCERS


def test_a_requirement_page_lists_its_producers_after_the_assumption() -> None:
    from autonomous_agent.nodes.render import producers_line

    producers = [
        {"outcome": "the card declines", "system": "billing-stub", "today": False},
        {"outcome": "the order moves", "system": "orders", "today": True},
    ]
    page = requirement_page(_moving(producers=producers))
    assert _headings(page) == [
        *REQUIREMENT_HEADINGS[:-1],
        "## Producers",
        REQUIREMENT_HEADINGS[-1],
    ]
    section = page[page.index("## Producers") : page.index("## Scope terms")]
    assert section == (
        "## Producers\n\n"
        "- the card declines - billing-stub (not today)\n"
        "- the order moves - orders (today)\n\n"
    )
    for producer in producers:
        assert producers_line([producer]) in section
    assert page.replace(section, "") == PAGE_WITHOUT_PRODUCERS
