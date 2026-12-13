"""A research dispatch records how much of what it asks about is on the earlier role's page.

Per question: how many files it names and how many of them the page names. Nothing is skipped -
a question about a file on the page usually asks for what the page does not hold.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.grounding.research_dispatch import (
    EARLIER_PAGE_KEY,
    earlier_page_overlap,
    named_files,
    page_overlap,
)

PAGE = (
    "## orders\n"
    "- `src/main/java/orders/service/OrderServiceImpl.java` settles an order.\n"
    "- LedgerClient.java posts to the ledger.\n"
)
QUESTIONS = [
    "In orders, file src/main/java/orders/service/OrderServiceImpl.java: who calls settle?",
    "Read `billing/Invoice.java` and LedgerClient.java and report the fields.",
    "Which services call POST /api/v1/orders/settle?",
]


def test_the_files_a_question_names() -> None:
    assert named_files(QUESTIONS[0]) == ["src/main/java/orders/service/OrderServiceImpl.java"]
    assert named_files(QUESTIONS[1]) == ["billing/Invoice.java", "LedgerClient.java"]
    assert named_files(QUESTIONS[2]) == []
    assert named_files("version 1.2 of the api, e.g. the route") == []


def test_the_overlap_is_counted_per_question() -> None:
    overlap = page_overlap(QUESTIONS, PAGE)
    assert overlap == {
        "questions": 3,
        "naming_files": 2,
        "files": 3,
        "on_page": 2,
        "all_on_page": 1,
        "per_question": [[1, 1], [2, 1], [0, 0]],
    }


def test_a_file_is_on_the_page_by_its_path_or_its_name() -> None:
    assert page_overlap(["Read orders/service/OrderServiceImpl.java"], PAGE)["on_page"] == 1
    assert page_overlap(["Read OrderService.java"], PAGE)["on_page"] == 0


def test_the_page_is_read_from_the_shared_directory(tmp_path: Path) -> None:
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "business.md").write_text(PAGE, encoding="utf-8")
    ledger = {"shared": str(tmp_path)}
    assert EARLIER_PAGE_KEY == "earlier_page"
    assert earlier_page_overlap(QUESTIONS, ledger, "architect_design")["on_page"] == 2
    assert earlier_page_overlap(QUESTIONS, ledger, "business") is None, "its own page"
    assert earlier_page_overlap(QUESTIONS, {"shared": str(tmp_path / "none")}, "x") is None
    assert earlier_page_overlap(QUESTIONS, None, "architect_design") is None


def test_the_dispatch_event_carries_the_overlap_and_every_job_still_runs(tmp_path: Path) -> None:
    import asyncio

    from autonomous_agent.grounding.research_dispatch import dispatch
    from autonomous_agent.ledger import read_trace
    from tests.unit.test_aa1047_withdrawn_tool_and_researchers import Lab, _session

    ledger = _session(tmp_path, "role-design-1")
    page = Path(ledger["shared"]) / "research" / "business.md"
    page.parent.mkdir(parents=True)
    page.write_text(PAGE, encoding="utf-8")
    lab = Lab()
    record = asyncio.run(
        dispatch(
            QUESTIONS,
            lab,
            semaphore=asyncio.Semaphore(3),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=3,
            role="architect_design",
        )
    )
    assert [job.status for job in record.jobs] == ["done"] * 3, "nothing is skipped"
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == "dispatch"]
    assert event[EARLIER_PAGE_KEY]["per_question"] == [[1, 1], [2, 1], [0, 0]]
