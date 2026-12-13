"""The Business researchers' digests reach the Architect.

The requirements gate writes the accepted digests of the Business Agent's dispatches to one shared
page and the hand-off note names that page beside the others. With the setting off, or with no
accepted digest, there is no page and the note is what it was. The page is bounded by the digest
budget and a malformed research record costs the run nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import RESEARCH_BUSINESS_DIGESTS_ENV, Settings
from autonomous_agent.contracts import RequirementSet
from autonomous_agent.grounding.research import NOTES_BUDGET_CHARS, RESEARCH_KEY
from autonomous_agent.ledger import RunLedger, new_run, read_trace, shared_dir
from autonomous_agent.nodes import req_gate
from autonomous_agent.nodes.req_gate import architect_payload, build_req_gate
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, business_research_page

PAGE = "research/business.md"

VALIDATED: dict[str, Any] = {
    "status": "validated",
    "blocked_reason": None,
    "requirements": [
        {
            "id": "R1",
            "statement": "The invoice is addressed to the operating company.",
            "input": "i",
            "logic": "l",
            "measurable_output": "m",
            "acceptance_criteria": ["a"],
            "existing_surfaces": [],
            "assumption": None,
        }
    ],
    "markdown": "# Requirements\n\n## R1\n",
    "guidance": {
        "queries": ["requirement template"],
        "sources": ["wiki@main::Product Standards"],
        "fallback_used": False,
        "summary": "requirements are stated as input / logic / measurable output",
    },
}

COMPONENT = "billing-service@main::billing.InvoiceService.address#1:9b1e00"
DEPENDENT = "orders@main::orders.CheckoutController.confirm#1:77aa01"


def _digest(notes: str = "The invoice address is read from the order header.") -> dict[str, Any]:
    return {
        "query": "Where is the invoice address set?",
        "components": [COMPONENT],
        "services": ["billing-service"],
        "files": ["billing-service/src/main/java/billing/InvoiceService.java"],
        "dependents": [
            {
                "component": DEPENDENT,
                "service": "orders",
                "file": "orders/src/main/java/orders/CheckoutController.java",
                "via": "CALLS_REMOTE",
                "effect": "Reads `address` from the response; a renamed field breaks it.",
            }
        ],
        "shared_resources": [],
        "notes": notes,
    }


def _job(job: int, digest: dict[str, Any] | None, query: str = "") -> dict[str, Any]:
    return {
        "job": job,
        "query": query or (digest or {}).get("query", "an unanswered question"),
        "status": "done" if digest is not None else "failed",
        "digest": digest,
    }


def _record(role: str, jobs: list[dict[str, Any]], dispatch: int = 1) -> dict[str, Any]:
    return {"role": role, "dispatch": dispatch, "jobs": jobs}


def _ledger(tmp_path: Path) -> RunLedger:
    return new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )


def _set() -> RequirementSet:
    return RequirementSet.model_validate(VALIDATED)


def _page(ledger: RunLedger) -> Path:
    return shared_dir(ledger) / PAGE


def test_the_layout_names_the_page() -> None:
    assert SHARED_PATHS.business_research == PAGE


def test_the_gate_writes_the_accepted_business_digests_to_the_shared_page(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest()), _job(2, None)])]

    architect_payload(_set(), ledger, business_digests=True)

    text = _page(ledger).read_text(encoding="utf-8")
    # Per job: the question, what it names, its notes.
    assert "Where is the invoice address set?" in text
    assert COMPONENT in text
    assert "billing-service" in text
    assert "billing-service/src/main/java/billing/InvoiceService.java" in text
    assert DEPENDENT in text and "CALLS_REMOTE" in text and "a renamed field breaks it" in text
    assert "The invoice address is read from the order header." in text
    # A job without a digest has nothing to hand over.
    assert "an unanswered question" not in text
    event = [e for e in read_trace(ledger) if e.get("phase") == req_gate.SHARED_PAGES][-1]
    assert PAGE in event["files"]


def test_only_the_business_agents_dispatches_are_on_the_page(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    other = _digest("Notes of another role's researcher.")
    other["query"] = "A question another role asked"
    ledger[RESEARCH_KEY] = [
        _record("business", [_job(1, _digest())]),
        _record("architect_design", [_job(1, other)]),
        {"dispatch": 3, "jobs": [_job(1, other)]},
    ]

    architect_payload(_set(), ledger, business_digests=True)

    text = _page(ledger).read_text(encoding="utf-8")
    assert "Where is the invoice address set?" in text
    assert "A question another role asked" not in text


def test_the_note_names_the_page_beside_the_other_pages(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]

    note = architect_payload(_set(), ledger, business_digests=True)

    assert isinstance(note, str)
    assert f"- `{PAGE}` — " in note
    assert f"- `{SHARED_PATHS.requirements_index}` — " in note
    # The note lists the page; it never carries a digest.
    assert "The invoice address is read from the order header." not in note
    assert COMPONENT not in note


def test_off_writes_no_page_and_leaves_the_payload_unchanged(tmp_path: Path) -> None:
    with_research = _ledger(tmp_path / "a")
    with_research[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    without = _ledger(tmp_path / "b")

    off = architect_payload(_set(), with_research, business_digests=False)

    assert not _page(with_research).exists()
    assert off == architect_payload(_set(), without, business_digests=False)
    assert PAGE not in off


@pytest.mark.parametrize(
    "research",
    [
        None,
        [],
        [_record("business", [_job(1, None)])],
        [_record("architect_design", [_job(1, _digest())])],
    ],
)
def test_no_research_writes_no_page_and_leaves_the_payload_unchanged(
    tmp_path: Path, research: Any
) -> None:
    ledger = _ledger(tmp_path / "a")
    if research is not None:
        ledger[RESEARCH_KEY] = research
    plain = _ledger(tmp_path / "b")

    on = architect_payload(_set(), ledger, business_digests=True)

    assert not _page(ledger).exists()
    assert on == architect_payload(_set(), plain, business_digests=False)
    event = [e for e in read_trace(ledger) if e.get("phase") == req_gate.SHARED_PAGES][-1]
    assert PAGE not in event["files"] and "why" not in event


def test_the_setting_decides_when_the_caller_passes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on = _ledger(tmp_path / "a")
    on[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    monkeypatch.delenv(RESEARCH_BUSINESS_DIGESTS_ENV, raising=False)
    assert Settings.from_env({"LOREKEEPER_PYTHON": "/x"}).research_business_digests is True
    assert PAGE in architect_payload(_set(), on)
    assert _page(on).exists()

    off = _ledger(tmp_path / "b")
    off[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    monkeypatch.setenv(RESEARCH_BUSINESS_DIGESTS_ENV, "false")
    assert PAGE not in architect_payload(_set(), off)
    assert not _page(off).exists()


def test_the_gate_node_hands_the_page_over_and_takes_the_switch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path / "a")
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    text = _set().model_dump_json()

    gate = build_req_gate(ledger, business_digests=True)
    payload = gate.func(text, ledger)
    assert PAGE in payload and _page(ledger).exists()

    quiet = _ledger(tmp_path / "b")
    quiet[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    payload = build_req_gate(quiet, business_digests=False).func(text, quiet)
    assert PAGE not in payload and not _page(quiet).exists()


def test_each_digests_notes_are_cut_at_the_digest_budget(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    long = "n" * (NOTES_BUDGET_CHARS + 5_000) + "TAIL"
    short = "A short answer."
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest(long)), _job(2, _digest(short))])]

    architect_payload(_set(), ledger, business_digests=True)

    text = _page(ledger).read_text(encoding="utf-8")
    assert "n" * NOTES_BUDGET_CHARS in text
    assert "n" * (NOTES_BUDGET_CHARS + 1) not in text
    assert "TAIL" not in text
    assert f"cut at {NOTES_BUDGET_CHARS:,} characters" in text
    assert short in text
    assert text.count("cut at") == 1


def test_the_renderer_cuts_at_the_bound_it_is_given() -> None:
    page = business_research_page(
        [_record("business", [_job(1, _digest("abcdefghij"))])], notes_max=4
    )
    assert "abcd" in page and "abcde" not in page
    assert business_research_page([], notes_max=4) == ""


@pytest.mark.parametrize(
    "research",
    [
        "not a list",
        [None, 7, "x"],
        [{"role": "business", "jobs": "nope"}],
        [{"role": "business", "jobs": [None, 3, {"digest": "text"}, {"digest": {"notes": 9}}]}],
        [
            {
                "role": "business",
                "jobs": [
                    {
                        "job": "x",
                        "digest": {
                            "query": None,
                            "components": "one",
                            "dependents": [None, {"component": 4}],
                            "notes": None,
                        },
                    }
                ],
            }
        ],
    ],
)
def test_a_malformed_research_record_never_raises(tmp_path: Path, research: Any) -> None:
    assert isinstance(business_research_page(research, notes_max=10), str)
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = research

    note = architect_payload(_set(), ledger, business_digests=True)

    assert isinstance(note, str) and note.startswith(req_gate.NOTE_HEADING)
    assert (shared_dir(ledger) / SHARED_PATHS.requirements_index).exists()


def test_a_failing_page_write_keeps_the_other_pages_and_the_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    real = req_gate.write_shared

    def refusing(target: RunLedger, relative: str, text: str) -> Path:
        if relative == PAGE:
            raise OSError("disk refused the page")
        return real(target, relative, text)

    monkeypatch.setattr(req_gate, "write_shared", refusing)

    note = architect_payload(_set(), ledger, business_digests=True)

    assert isinstance(note, str) and PAGE not in note
    assert (shared_dir(ledger) / SHARED_PATHS.requirements_index).exists()
    event = [e for e in read_trace(ledger) if e.get("phase") == req_gate.SHARED_PAGES][-1]
    assert PAGE not in event["files"] and "disk refused the page" in event["why"]


def test_a_blocked_set_gets_no_page(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    blocked = RequirementSet.model_validate(
        {
            **VALIDATED,
            "status": "blocked",
            "blocked_reason": "two asks contradict",
            "requirements": [],
        }
    )

    assert isinstance(architect_payload(blocked, ledger, business_digests=True), dict)
    assert not _page(ledger).exists()
