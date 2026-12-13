"""Fulfilment by acceptance criterion: the run-end table credits a task to the criteria it cites.

Every run here is a hand-written `trace.jsonl` plus the requirement briefs `req_gate` stashes in the
ledger, because the fulfilment is computed from the recorded citations and never from model output.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.ledger import RunLedger, append_trace, new_run, read_trace, write_artifact
from autonomous_agent.nodes.terminal import (
    CITED_AS_A_WHOLE,
    NOT_COVERED,
    NOT_DEMONSTRATED,
    annotate_requirements,
    annotate_requirements_document,
    requirement_fulfilment,
)

LATENCY = "WHEN an order is submitted, THE Service SHALL answer within 200 ms."
PLAIN = "WHEN an order is submitted, THE Service SHALL store it."
REJECT = "THE Service SHALL reject an order without a customer."


def _ledger(tmp_path: Path, *, implement_code: bool = True) -> RunLedger:
    return new_run(
        Settings.from_env(
            {
                "LOREKEEPER_PYTHON": "/x",
                "AA_RUNS_DIR": str(tmp_path),
                "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
            }
        ),
        "r1",
    )


def _requirements(led: RunLedger, criteria: dict[str, list[str]]) -> None:
    """The requirement briefs and the gate's exit event, as `req_gate` leaves them."""
    led["requirements"] = [
        {"id": rid, "statement": f"Requirement {rid}", "acceptance_criteria": list(texts)}
        for rid, texts in criteria.items()
    ]
    append_trace(
        led,
        {
            "node": "req_gate",
            "phase": "exit",
            "status": "validated",
            "requirement_ids": list(criteria),
        },
    )


def _task(
    tid: str, title: str, reqs: list[str], *, done: bool = True, stories: list[str] | None = None
) -> dict[str, object]:
    return {
        "id": tid,
        "title": title,
        "requirement_ids": reqs,
        "story_ids": stories or [],
        "done": done,
        "optional": False,
    }


def _plan(
    led: RunLedger,
    tasks: list[dict[str, object]],
    *,
    stories: dict[str, list[str]] | None = None,
    steps: dict[str, list[str]] | None = None,
) -> None:
    append_trace(led, {"node": "design_gate", "phase": "exit", "stories": stories or {}})
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": tasks,
            "implemented": True,
            "implementation": None,
            "unverified": {},
            "deviations": [],
        },
    )
    if steps is not None:
        write_artifact(
            led,
            "tasks.json",
            json.dumps({"tasks": [{"id": tid, "steps": lines} for tid, lines in steps.items()]}),
        )


def _by_criterion(led: RunLedger, requirement_id: str) -> dict[str, tuple[list[str], str]]:
    item = next(f for f in requirement_fulfilment(led) if f.requirement_id == requirement_id)
    return {c.criterion_id: ([tid for tid, _ in c.tasks], c.status) for c in item.criteria}


def _doc(*ids: str) -> str:
    body = ["# Requirements Document", ""]
    for rid in ids:
        body += [f"### Requirement {rid}: Orders", "", "#### Acceptance Criteria", "", "1. x", ""]
    return "\n".join(body)


def test_there_is_one_row_per_acceptance_criterion(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN, REJECT], "R2": [PLAIN]})
    _plan(led, [_task("T1", "Store the order", ["R1.1"])])

    fulfilment = requirement_fulfilment(led)

    assert [f.requirement_id for f in fulfilment] == ["R1", "R2"]
    assert [c.criterion_id for c in fulfilment[0].criteria] == ["R1.1", "R1.2"]
    assert [c.text for c in fulfilment[0].criteria] == [PLAIN, REJECT]
    assert [c.criterion_id for c in fulfilment[1].criteria] == ["R2.1"]


def test_a_task_citing_a_criterion_is_credited_to_that_criterion_only(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN, REJECT, PLAIN]})
    _plan(
        led,
        [
            _task("T1", "Store the order", ["R1.1"]),
            _task("T2", "Reject the order", ["1.2", "R1.1"]),
        ],
    )

    rows = _by_criterion(led, "R1")

    assert rows["R1.1"] == (["T1", "T2"], "reported done (2 of 2 tasks)")
    assert rows["R1.2"] == (["T2"], "reported done (1 of 1 task)")
    assert rows["R1.3"][0] == []
    item = requirement_fulfilment(led)[0]
    assert item.whole == [], "a task that cites a criterion is not also cited as a whole"


def test_a_task_citing_a_whole_requirement_is_listed_under_the_requirement(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN, REJECT]})
    _plan(
        led,
        [
            _task("T1", "Build the order flow", ["R1"]),
            _task("T2", "Wire the story", ["R9"], stories=["S1"], done=False),
        ],
        stories={"S1": ["R1"]},
    )

    item = requirement_fulfilment(led)[0]

    assert item.whole == [("T1", True), ("T2", False)]
    assert all(c.tasks == [] for c in item.criteria), "not spread under each criterion"
    assert CITED_AS_A_WHOLE == "cited as a whole"
    assert f"{CITED_AS_A_WHOLE} by 2 tasks (1 reported done)" in item.status
    annotated = annotate_requirements(_doc("R1"), [item], implementing=True)
    assert annotated is not None
    assert f"| R1 — Orders | {CITED_AS_A_WHOLE}: T1 (done), T2 (planned) |" in annotated[0]


def test_a_criterion_no_task_cites_reads_not_covered(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN, REJECT]})
    _plan(led, [_task("T1", "Store the order", ["R1.1"])])

    rows = _by_criterion(led, "R1")

    assert rows["R1.2"] == ([], NOT_COVERED)
    assert rows["R1.1"][1] == "reported done (1 of 1 task)"


def test_a_numeric_criterion_without_a_measuring_test_reads_not_demonstrated(
    tmp_path: Path,
) -> None:
    numeric = [
        LATENCY,
        "THE Service SHALL answer in 2 seconds.",
        "THE Service SHALL keep 99.9 percent of orders.",
        "THE Service SHALL keep 95% of orders.",
        "THE Service SHALL return at most 50 orders.",
        "THE Service SHALL confirm no later than 3 retries.",
        "THE Service SHALL answer in 300 milliseconds.",
    ]
    led = _ledger(tmp_path)
    _requirements(led, {"R1": numeric})
    cited = [f"R1.{n}" for n in range(1, len(numeric) + 1)]
    _plan(led, [_task("T1", "Build the order flow", cited)])

    rows = _by_criterion(led, "R1")

    assert NOT_DEMONSTRATED == "not demonstrated"
    assert {status for _, status in rows.values()} == {NOT_DEMONSTRATED}


def test_a_criterion_without_a_number_is_never_not_demonstrated(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN, "THE Service SHALL follow section 4 of the guide."]})
    _plan(led, [_task("T1", "Build the order flow", ["R1.1", "R1.2"])])

    rows = _by_criterion(led, "R1")

    assert [status for _, status in rows.values()] == ["reported done (1 of 1 task)"] * 2


def test_a_title_naming_a_test_of_the_criterion_demonstrates_it(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [LATENCY, LATENCY, LATENCY]})
    _plan(
        led,
        [
            _task("T1", "Add a latency test for R1.1", ["R1.1"]),
            _task("T2", "Add a test asserting an answer in 200 ms", ["R1.2"]),
            _task("T3", "Add a test of the order flow", ["R1.3"]),
        ],
    )

    rows = _by_criterion(led, "R1")

    assert rows["R1.1"][1] == "reported done (1 of 1 task)", "the word test and the criterion id"
    assert rows["R1.2"][1] == "reported done (1 of 1 task)", "the word test and the number"
    assert rows["R1.3"][1] == NOT_DEMONSTRATED, "a test that names neither measures nothing here"


def test_a_step_naming_a_test_of_the_criterion_demonstrates_it(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [LATENCY, LATENCY]})
    _plan(
        led,
        [
            _task("T1", "Build the order flow", ["R1.1"]),
            _task("T2", "Build the order flow again", ["R1.2"]),
        ],
        steps={
            "T1": ["Edit the handler", "Add OrderLatencyTest: 200 ms budget"],
            "T2": ["Edit the handler"],
        },
    )

    rows = _by_criterion(led, "R1")

    assert rows["R1.1"][1] == "reported done (1 of 1 task)"
    assert rows["R1.2"][1] == NOT_DEMONSTRATED


def test_a_demonstrated_criterion_counts_its_ticked_tasks(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [LATENCY]})
    _plan(
        led,
        [
            _task("T1", "Add a latency test for R1.1", ["R1.1"]),
            _task("T2", "Tune the handler", ["R1.1"], done=False),
        ],
    )

    assert _by_criterion(led, "R1")["R1.1"][1] == "partly implemented (1 of 2 tasks reported done)"


def test_the_heading_marker_summarises_the_criteria(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN, PLAIN, PLAIN, PLAIN, LATENCY, REJECT]})
    _plan(
        led,
        [_task("T1", "Build the order flow", ["R1.1", "R1.2", "R1.3", "R1.4", "R1.5"])],
    )
    write_artifact(led, "requirements.md", _doc("R1"))

    assert annotate_requirements_document(led) == ["R1"]

    summary = "4 of 6 criteria reported done, 1 not demonstrated, 1 not covered"
    document = (Path(led["run_dir"]) / "requirements.md").read_text(encoding="utf-8")
    assert f"### Requirement R1: Orders — **Fulfilment:** {summary}" in document
    assert "| R1.5 — " in document and f"| T1 (done) | {NOT_DEMONSTRATED} |" in document
    assert f"| — | {NOT_COVERED} |" in document
    event = next(e for e in read_trace(led) if e["node"] == "requirements_fulfilment")
    assert event["fulfilment"] == {"R1": summary}
    assert event["criteria"]["R1.5"] == NOT_DEMONSTRATED


def test_a_requirement_nothing_reaches_still_reads_not_covered(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN], "R2": [PLAIN, REJECT]})
    _plan(led, [_task("T1", "Store the order", ["R1.1"])])

    item = requirement_fulfilment(led)[1]

    assert item.status == NOT_COVERED, "the verdict status.md reports for the same requirement"
    assert [c.status for c in item.criteria] == [NOT_COVERED, NOT_COVERED]


def test_the_section_says_what_not_demonstrated_means(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [LATENCY]})
    _plan(led, [_task("T1", "Build the order flow", ["R1.1"])])
    write_artifact(led, "requirements.md", _doc("R1"))

    annotate_requirements_document(led)
    annotate_requirements_document(led)

    document = (Path(led["run_dir"]) / "requirements.md").read_text(encoding="utf-8")
    paragraph = next(p for p in document.split("\n\n") if p.startswith("A criterion reads `not d"))
    assert "states a number" in paragraph and "names a test" in paragraph
    assert document.count("A criterion reads `not demonstrated`") == 1, "re-issued, not stacked"
    assert document.count("| R1.1 — ") == 1


def test_a_run_without_recorded_criteria_keeps_the_requirement_verdict(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _requirements(led, {"R1": [PLAIN]})
    del led["requirements"]
    _plan(led, [_task("T1", "Store the order", ["R1.1"])])

    item = requirement_fulfilment(led)[0]

    assert item.criteria == [] and item.status == "reported done (1 of 1 task)"
