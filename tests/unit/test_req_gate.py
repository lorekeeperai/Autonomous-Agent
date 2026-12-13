"""`nodes/req_gate.py`: the Business Agent's gate, its three exits, and its deliverable.

Each role runs exactly once, so this gate is the *only* thing that ever reads the
Business Agent's artifact. What it lets through is what the rest of the run believes.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent.base import NodeResult, Status

from autonomous_agent.config import Settings
from autonomous_agent.contracts import RequirementSet
from autonomous_agent.ledger import RunLedger, new_run, read_trace, shared_dir
from autonomous_agent.nodes import req_gate as req_gate_module
from autonomous_agent.nodes.base import node_result, payload_of
from autonomous_agent.nodes.render import OVERVIEW_SOFT_LIMIT_CHARS, render_requirements
from autonomous_agent.nodes.req_gate import (
    REQUIREMENTS_KEY,
    UNREADABLE,
    architect_payload,
    build_req_gate,
    gate_status,
    parse_requirement_set,
    requirements_blocked,
    requirements_unreadable,
    requirements_validated,
    stashed_requirements,
)
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, requirement_path
from autonomous_agent.nodes.terminal import MALFORMED_PAYLOAD, VERBOSITY_KEY
from autonomous_agent.roles.factory import load_prompt
from autonomous_agent.verbosity import FIELD_BUDGETS, VERBOSITY

GUIDANCE = {
    "queries": ["requirement template", "acceptance criteria notation"],
    "sources": ["wiki@main::Product Standards"],
    "fallback_used": False,
    "summary": "requirements are stated as input / logic / measurable output",
}

VALIDATED: dict[str, Any] = {
    "status": "validated",
    "blocked_reason": None,
    "requirements": [
        {
            "id": "R-1",
            "statement": "s",
            "input": "i",
            "logic": "l",
            "measurable_output": "m",
            "acceptance_criteria": ["a"],
            "existing_surfaces": [],
            "assumption": None,
        }
    ],
    "markdown": "# Requirements\n\n## R-1\n",
    "guidance": GUIDANCE,
}
BLOCKED: dict[str, Any] = {
    "status": "blocked",
    "blocked_reason": "R-1 and R-2 cannot both hold; the prompt asks for opposite behaviour",
    "requirements": [],
    "guidance": GUIDANCE,
}


def _requirement(rid: str, statement: str) -> dict[str, Any]:
    return {
        **VALIDATED["requirements"][0],
        "id": rid,
        "statement": statement,
        "acceptance_criteria": [
            f"WHEN {rid} is exercised THE system SHALL answer for {rid}",
            f"IF {rid} is refused THEN THE system SHALL say why",
        ],
    }


#: Three requirements with ids the roles actually choose (`R1`, not `R-1`), distinctive enough that
#: a statement or a criterion pasted into the hand-off note would be found there.
THREE: dict[str, Any] = {
    **VALIDATED,
    "requirements": [
        _requirement("R1", "The booking records the traveller's home company."),
        _requirement("R2", "The invoice is addressed to the operating company."),
        _requirement("R3", "The monthly report groups spend by company."),
    ],
}


def _ledger(tmp_path: Path) -> RunLedger:
    return new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )


def _state(payload: object) -> SimpleNamespace:
    """A GraphState stand-in holding the exact result shape the Graph stores.

    The Graph wraps a `MultiAgentBase` node's `MultiAgentResult` in an outer `NodeResult`, so a fake
    holding a bare string would exercise an extraction path production never takes.
    """
    inner = node_result("req_gate", payload)
    return SimpleNamespace(results={"req_gate": NodeResult(result=inner, status=Status.COMPLETED)})


#
# Parsing. The gate's input is a model turn, and the SDK prepends the stakeholder's prompt to it.
#


def test_parse_tolerates_prose_around_the_json() -> None:
    rs = parse_requirement_set("Here you go:\n" + json.dumps(VALIDATED) + "\nHope that helps.")
    assert rs.requirements[0].id == "R-1"


def test_parse_rejects_text_with_no_artifact() -> None:
    with pytest.raises(ValueError, match="no RequirementSet"):
        parse_requirement_set("I could not decide.")


def test_a_prompt_quoting_json_does_not_shadow_the_requirement_set() -> None:
    """The stakeholder's prompt is prepended to req_gate's input by the SDK. A prompt that quotes a
    valid payload must not be picked as the artifact.
    """
    text = (
        'Original Task: the reach endpoint should return {"reach": 123, "frequency": 4}\n'
        "\nInputs from previous nodes:\n\nFrom business:\n  - Agent: " + json.dumps(VALIDATED)
    )
    assert parse_requirement_set(text).requirements[0].id == "R-1"


#
# The three exits.
#


def test_the_three_gate_exits_are_exhaustive_and_mutually_exclusive() -> None:
    """Whatever the gate emits, exactly one edge out of `req_gate` is traversable.

    `graph.py` gives `req_gate` three exits and nothing else; a payload that satisfied none would
    leave the run with no next node and no `HALT.md`, and one that satisfied two would fork it.
    """
    payloads: list[object] = [
        json.dumps(VALIDATED),
        json.dumps(BLOCKED),
        "could not read anything",
        "{}",
        # The gate's own refusal payload, which is what an unreadable artifact actually produces.
        {"halt_reason": MALFORMED_PAYLOAD, "detail": "req_gate could not read a RequirementSet."},
        # The hand-off note a validated set actually produces — built through a ledger
        # that says nothing, which also proves the page writes and their trace event never raise.
        architect_payload(RequirementSet.model_validate(VALIDATED), {}),
        # A note with a verdict this gate never writes is not one it wrote: unreadable, not validated.
        "# Hand-off from req_gate\n\n**Verdict:** accepted\n",
    ]
    for payload in payloads:
        state = _state(payload)
        kwargs: dict[str, dict[str, object]] = {"invocation_state": {}}
        traversable = [
            requirements_validated(state, **kwargs),
            requirements_blocked(state, **kwargs),
            requirements_unreadable(state, **kwargs),
        ]
        assert sum(traversable) == 1, (payload, traversable)


def test_gate_status_never_raises_and_names_the_three_answers() -> None:
    """`should_traverse` has no exception handling, so a raise from here ends the run at
    `Status.FAILED` with no `escalate`, no `HALT.md` and no explanation."""
    assert gate_status(_state(json.dumps(VALIDATED))) == "validated"
    assert gate_status(_state(json.dumps(BLOCKED))) == "blocked"
    assert gate_status(_state("prose, not an artifact")) == UNREADABLE
    # A `status` the contract does not allow is a ValidationError, which is a ValueError.
    assert gate_status(_state('{"status": "maybe", "requirements": []}')) == UNREADABLE
    # A `blocked` set with no reason is the same event: the contract refuses it, the gate reports it.
    assert gate_status(_state('{"status": "blocked", "requirements": []}')) == UNREADABLE


#
# The deliverable. This gate is the first place `requirements.md` exists as a validated object
# rather than as a model's claim about one, which is why the document is banked here.
#


async def test_a_validated_set_writes_both_documents_into_both_roots(tmp_path: Path) -> None:
    """The customer's requirement is that `requirements.md` is saved to the artifacts directory, and
    the pipeline's own requirement is that `requirements.json` is where the next gate joins on ids.
    Neither substitutes for the other, so a run has to produce both, twice over."""
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async(json.dumps(VALIDATED), led)

    run_dir = Path(led["run_dir"])
    artifacts = Path(led["artifacts_dir"])
    assert json.loads((run_dir / "requirements.json").read_text())["status"] == "validated"
    # Rendered by the gate from the fields, not the Business Agent's bytes: the
    # file starts with the rendered title and carries the role's `markdown` as its Overview.
    document = (run_dir / "requirements.md").read_text(encoding="utf-8")
    assert document.startswith("# Requirements Document\n")
    assert VALIDATED["markdown"].strip() in document
    assert (artifacts / "requirements.md").read_text(encoding="utf-8") == document
    assert led["requirement_ids"] == ["R-1"]
    # The architect is handed the requirements as the hand-off note pointing at the pages under
    # `shared/`, and `design_gate` traces against the ids recorded above.
    assert gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"


async def test_requirements_md_is_rendered_and_the_architect_payload_carries_the_stand_in(
    tmp_path: Path,
) -> None:
    """The document is derived; the hand-off is the note.

    `requirements.md` is `render_requirements(...)` in both roots — the title, the Business Agent's
    `markdown` as the Overview under `## Introduction`, one `### Requirement <id>:` heading per
    requirement. The Architect's payload is the hand-off note — a heading, the verdict, the guidance
    and the file index — and the fields are on disk under `shared/`, one page per requirement, where
    the Architect reads them with `shared_read`. No Overview reaches the Architect, and
    `gate_status` reads the note as a validated set.
    """
    led = _ledger(tmp_path)
    overview = "The reach endpoint exists so planners can quote one count without a spreadsheet."
    authored = {**VALIDATED, "markdown": overview}
    subject = RequirementSet.model_validate(authored)
    result = await build_req_gate(led).invoke_async(json.dumps(authored), led)

    rendered = render_requirements(subject)
    run_dir, artifacts = Path(led["run_dir"]), Path(led["artifacts_dir"])
    assert (run_dir / "requirements.md").read_text(encoding="utf-8") == rendered
    assert (artifacts / "requirements.md").read_text(encoding="utf-8") == rendered
    assert rendered.startswith("# Requirements Document\n")
    assert "## Introduction\n\n" + overview in rendered
    assert "### Requirement R-1: s" in rendered

    text = payload_of(result.results["req_gate"])
    assert text.startswith("# Hand-off from req_gate\n"), "the note, not the JSON (24/09/2026)"
    assert "**Verdict:** validated R-1 (1 requirement)" in text
    assert overview not in text, "no authored Overview reaches the Architect"
    with pytest.raises(ValueError, match="no RequirementSet"):
        parse_requirement_set(text)
    assert gate_status(_state(text)) == "validated"
    # A short Overview is not a finding.
    assert not [e for e in read_trace(led) if e["phase"] == "overview_oversize"]


async def test_an_oversize_overview_is_a_trace_event_not_a_refusal(tmp_path: Path) -> None:
    """An Overview over `OVERVIEW_SOFT_LIMIT_CHARS` is reported — one `req_gate`/`overview_oversize`
    event with the size — and never refused: the set validates, the document is written, the payload
    is the validated set. The bound is the prompt's; the gate only says when it was missed."""
    led = _ledger(tmp_path)
    long = ("The reach endpoint exists so planners can quote one count. " * 200)[:8_000]
    assert len(long) == 8_000 > OVERVIEW_SOFT_LIMIT_CHARS
    result = await build_req_gate(led).invoke_async(
        json.dumps({**VALIDATED, "markdown": long}), led
    )

    # The note; `gate_status` is what reads it as a validated set.
    assert gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"
    assert (Path(led["run_dir"]) / "requirements.md").is_file()
    events = [e for e in read_trace(led) if e["node"] == "req_gate"]
    (oversize,) = [e for e in events if e["phase"] == "overview_oversize"]
    assert oversize == {"node": "req_gate", "phase": "overview_oversize", "chars": 8_000}
    assert events[-1]["phase"] == "exit", "the exit event stays the last thing this gate records"


async def test_verbosity_findings_are_recorded_and_never_refuse(tmp_path: Path) -> None:
    """A field over its budget is *measured*
    — one `req_gate`/`verbosity` event and the findings on the ledger for `status.md` — and is never a
    refusal. One event either way, so `0` says "measured, none over" where an absent event could not,
    and the gate's exit is the same with findings and without: the prompt is the instrument that
    shortens a field, this is only the instrument's reading."""
    terse = _ledger(tmp_path / "terse")
    clean = await build_req_gate(terse).invoke_async(json.dumps(VALIDATED), terse)

    events = [e for e in read_trace(terse) if e["node"] == "req_gate"]
    (measured,) = [e for e in events if e["phase"] == VERBOSITY]
    assert measured == {"node": "req_gate", "phase": VERBOSITY, "findings": 0}
    assert terse[VERBOSITY_KEY] == []
    assert events[-1]["phase"] == "exit", "the exit event stays the last thing this gate records"

    padded = _ledger(tmp_path / "padded")
    budget = FIELD_BUDGETS[RequirementSet.__name__]["statement"]
    statement = "WHEN a booking is made THE system SHALL record the traveller's home company. " * 3
    assert len(statement) > budget
    over = {**VALIDATED, "requirements": [{**VALIDATED["requirements"][0], "statement": statement}]}
    flagged = await build_req_gate(padded).invoke_async(json.dumps(over), padded)

    assert gate_status(_state(payload_of(clean.results["req_gate"]))) == "validated"
    assert (
        gate_status(_state(payload_of(flagged.results["req_gate"]))) == "validated"
    ), "a finding is not a refusal: the same exit as the terse set"
    events = [e for e in read_trace(padded) if e["node"] == "req_gate"]
    (measured,) = [e for e in events if e["phase"] == VERBOSITY]
    assert measured == {"node": "req_gate", "phase": VERBOSITY, "findings": 1}
    assert padded[VERBOSITY_KEY] == [
        {"path": "requirements[R-1].statement", "chars": len(statement), "budget": budget}
    ]
    assert events[-1]["phase"] == "exit"


async def test_a_validated_set_stashes_the_requirement_text_for_the_developer(
    tmp_path: Path,
) -> None:
    """The ids alone are not enough.

    Downstream of this gate only the id travels unless the text is banked: the Developer would cite
    requirement ids and tick its own `done` boxes for wording it had seen solely through the
    architect's paraphrase, and a requirement the architect narrowed or dropped half of would be
    undetectable from there. The gate that first validates the requirements is the place to bank
    the text, for the same reason it banks `requirements.md`.
    """
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(VALIDATED), led)

    assert led[REQUIREMENTS_KEY] == [
        {"id": "R-1", "statement": "s", "acceptance_criteria": ["a"]}
    ], "id, statement and acceptance criteria — what a reader needs to judge coverage"
    # And the ids stay where every gate's set arithmetic already joins on them.
    assert led["requirement_ids"] == ["R-1"]


async def test_a_blocked_set_stashes_nothing_to_hand_on(tmp_path: Path) -> None:
    """A blocked set never reaches a Developer, and its `requirements` list is empty anyway. The key
    is still written, so `ledger.json` says "no requirements" rather than "this run predates the
    stash" — two different facts that `stashed_requirements` cannot tell apart."""
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(BLOCKED), led)
    assert led[REQUIREMENTS_KEY] == []


def test_a_ledger_from_before_the_stash_reads_as_empty_rather_than_raising() -> None:
    """A resumed run rehydrates `ledger.json` as it was written, so a run started before this field
    existed has no such key — and `design_gate` reads it on the path to the Developer, where a
    `KeyError` would cost the run a design it had already accepted. Degrade, never raise."""
    assert stashed_requirements({}) == []
    # Whatever an older or hand-edited ledger holds there, this answers with a list of dicts.
    assert stashed_requirements({REQUIREMENTS_KEY: None}) == []
    assert stashed_requirements({REQUIREMENTS_KEY: "R-1, R-2"}) == []
    assert stashed_requirements({REQUIREMENTS_KEY: ["R-1", {"id": "R-2"}]}) == [{"id": "R-2"}]
    # Not a mapping at all: `latest_payload`'s lesson, applied to the ledger.
    assert stashed_requirements(None) == []  # type: ignore[arg-type]


async def test_a_validated_set_records_the_ids_and_the_status_in_the_trace(tmp_path: Path) -> None:
    """`terminal.traceability_matrix` is computed from `trace.jsonl` and nothing else, and this is
    the event it reads the requirement ids from."""
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(VALIDATED), led)
    event = next(e for e in read_trace(led) if e["node"] == "req_gate" and e["phase"] == "exit")
    assert event["status"] == "validated"
    assert event["requirement_ids"] == ["R-1"]
    assert event["guidance_findings"] == []


async def test_a_validated_set_records_the_guidance_the_role_reported(tmp_path: Path) -> None:
    """Whether the run was grounded in the organisation's own conventions is a fact about the run,
    recorded by the gate that validated the artifact rather than by the role describing itself."""
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(VALIDATED), led)
    guidance = next(e for e in read_trace(led) if e["node"] == "guidance")
    assert guidance["role"] == "business"
    assert guidance["artifact"] == "requirements.md"
    assert guidance["queries"] == GUIDANCE["queries"]
    assert guidance["fallback_used"] is False
    assert guidance["findings"] == []


async def test_a_blocked_set_writes_no_requirements_md_at_all(tmp_path: Path) -> None:
    """Not even an empty one.

    A `blocked` RequirementSet legitimately has no markdown — the contract permits it, because a run
    blocked on an irreconcilable conflict never wrote a document. Writing the empty string anyway
    would put a `requirements.md` in the artifacts directory that reads as a lost deliverable, and
    `HALT.md`'s artifact trail would then point a human at it.
    """
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async(json.dumps(BLOCKED), led)

    assert not (Path(led["run_dir"]) / "requirements.md").exists()
    assert not (Path(led["artifacts_dir"]) / "requirements.md").exists()
    # The structured artifact is still banked: it carries the blocked reason a human reads.
    assert (Path(led["run_dir"]) / "requirements.json").is_file()
    assert "opposite behaviour" in payload_of(result.results["req_gate"])
    assert led["requirement_ids"] == []


async def test_a_blocked_set_still_records_its_guidance(tmp_path: Path) -> None:
    """The guidance record is about how the role worked, not about whether it succeeded — a blocked
    run that searched Lorekeeper and found nothing is exactly as worth recording as a validated one.
    """
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(BLOCKED), led)
    guidance = next(e for e in read_trace(led) if e["node"] == "guidance")
    assert guidance["role"] == "business"
    assert guidance["queries"] == GUIDANCE["queries"]


#
# The shared pages and the hand-off note. The requirements are written once, as pages under
# `shared/`; the Architect is handed a note that points at them. Nothing here is verified: the
# pages report what the artifact recorded.
#

REQUIREMENT_PAGE_HEADINGS = (
    "## Input",
    "## Logic",
    "## Measurable output",
    "## Acceptance criteria",
    "## Existing surfaces",
    "## Assumption",
    # The ask's looked-up terms.
    "## Scope terms",
)


async def test_a_validated_set_is_written_as_pages_and_handed_over_as_a_note(
    tmp_path: Path,
) -> None:
    """On `validated`, one page per
    requirement (`requirements/R<n>.md`), the index (`requirements.md`) and the Business Agent's
    guidance record (`guidance/business.md`) under `shared/`, and the payload is the hand-off note —
    heading, verdict, two or three sentences of guidance, the file index with the directory sentence
    — which `gate_status` reads as a validated set, so the three exits hold.
    """
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async(json.dumps(THREE), led)

    # The pages: every heading on every page, so a reader never guesses whether one was omitted.
    shared = shared_dir(led)
    index = (shared / SHARED_PATHS.requirements_index).read_text(encoding="utf-8")
    assert index.startswith("# Requirements\n")
    assert "read `requirements/R1.md` when you need R1" in index
    for req in THREE["requirements"]:
        rid = req["id"]
        assert f"| {rid} | {req['statement']} | 2 |" in index
        page = (shared / requirement_path(rid)).read_text(encoding="utf-8")
        assert page.startswith(f"# {rid}: {req['statement']}\n")
        for heading in REQUIREMENT_PAGE_HEADINGS:
            assert heading in page, (rid, heading)
        assert f"1. **{rid}.1** {req['acceptance_criteria'][0]}" in page
    guidance = (shared / SHARED_PATHS.guidance_dir / "business.md").read_text(encoding="utf-8")
    assert guidance.startswith("# Guidance: business\n")
    assert GUIDANCE["queries"][0] in guidance
    assert GUIDANCE["summary"] in guidance

    # The note: short, names every file and the directory in the user's sentence form, pastes nothing.
    text = payload_of(result.results["req_gate"])
    assert text.startswith("# Hand-off from req_gate\n")
    assert "**Verdict:** validated R1–R3 (3 requirements)" in text
    assert len(text) < 4_000
    assert "- `requirements.md` — " in text
    assert "- `guidance/business.md` — " in text
    assert (
        "- `requirements/` — one file per requirement; read `requirements/R1.md` when you need R1"
        in text
    )
    assert "acceptance criteria" in text, "build to the acceptance criteria"
    assert "R7.2" in text, "cite ids at criterion granularity"
    assert "wins" in text, "the requirement page wins over any paraphrase"
    assert "`shared_read`" in text, "read the index, then each page you design for"
    for req in THREE["requirements"]:
        assert req["statement"] not in text
        assert req["acceptance_criteria"][0] not in text
    assert GUIDANCE["summary"] not in text

    # Not the RequirementSet's JSON — and exactly one exit.
    with pytest.raises(ValueError, match="no RequirementSet"):
        parse_requirement_set(text)
    assert gate_status(_state(text)) == "validated"
    kwargs: dict[str, dict[str, object]] = {"invocation_state": {}}
    assert requirements_validated(_state(text), **kwargs) is True
    assert requirements_blocked(_state(text), **kwargs) is False
    assert requirements_unreadable(_state(text), **kwargs) is False

    # What the rest of the run reads: the stash, the ids, the documents.
    assert [r["id"] for r in led[REQUIREMENTS_KEY]] == ["R1", "R2", "R3"]
    assert led["requirement_ids"] == ["R1", "R2", "R3"]
    assert (Path(led["run_dir"]) / "requirements.md").is_file()
    assert (Path(led["run_dir"]) / "requirements.json").is_file()

    # One `shared_pages` event with the count and the files, before the exit event, which stays last.
    events = [e for e in read_trace(led) if e["node"] == "req_gate"]
    (pages,) = [e for e in events if e["phase"] == "shared_pages"]
    assert pages == {
        "node": "req_gate",
        "phase": "shared_pages",
        "pages": 5,
        "files": [
            "requirements.md",
            "requirements/R1.md",
            "requirements/R2.md",
            "requirements/R3.md",
            "guidance/business.md",
        ],
    }
    assert events[-1]["phase"] == "exit"


async def test_a_blocked_set_writes_no_shared_pages_and_keeps_its_payload(tmp_path: Path) -> None:
    """The blocked exit: the payload is the set as it came — `escalate` renders the
    blocked reason from it — nothing is written under `shared/`, and no `shared_pages` event says
    otherwise."""
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async(json.dumps(BLOCKED), led)

    assert not any(shared_dir(led).rglob("*")), "nothing under shared/"
    text = payload_of(result.results["req_gate"])
    assert json.loads(text)["status"] == "blocked"
    assert parse_requirement_set(text).blocked_reason == BLOCKED["blocked_reason"]
    assert gate_status(_state(text)) == "blocked"
    assert not [e for e in read_trace(led) if e.get("phase") == "shared_pages"]


async def test_an_unreadable_payload_writes_no_shared_pages(tmp_path: Path) -> None:
    """The unreadable exit: there is no validated set to page."""
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async("nothing here", led)
    assert not any(shared_dir(led).rglob("*"))
    assert not [e for e in read_trace(led) if e.get("phase") == "shared_pages"]


async def test_a_ledger_without_a_shared_directory_still_hands_over_the_note(
    tmp_path: Path,
) -> None:
    """A recorded or resumed run whose `ledger.json` predates the shared workspace
    records no `shared` directory, and `shared_dir` refuses to invent one. The gate skips the pages
    and hands over the note anyway — the Architect then finds no page to read, which is a worse run
    and not a failed one — and the `shared_pages` event says so: `pages` 0 and `why`."""
    led = _ledger(tmp_path)
    del led["shared"]
    result = await build_req_gate(led).invoke_async(json.dumps(THREE), led)

    text = payload_of(result.results["req_gate"])
    assert text.startswith("# Hand-off from req_gate\n")
    assert gate_status(_state(text)) == "validated"
    assert not (Path(led["run_dir"]) / "shared" / "requirements.md").exists()
    events = [e for e in read_trace(led) if e["node"] == "req_gate"]
    (pages,) = [e for e in events if e["phase"] == "shared_pages"]
    assert pages["pages"] == 0
    assert pages["files"] == []
    assert "shared" in pages["why"]
    assert events[-1]["phase"] == "exit"


async def test_a_failing_shared_page_write_does_not_discard_the_validated_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pages are records of work that has already succeeded, on the same terms as
    `requirements.md` and the guidance record: a full disk or a read-only mount costs the run its
    pages and the `shared_pages` event names the failure; it never costs the run the set."""
    led = _ledger(tmp_path)

    def explode(*_args: object, **_kwargs: object) -> Path:
        raise OSError("read-only file system")

    monkeypatch.setattr(req_gate_module, "write_shared", explode)
    result = await build_req_gate(led).invoke_async(json.dumps(THREE), led)

    text = payload_of(result.results["req_gate"])
    assert text.startswith("# Hand-off from req_gate\n")
    assert gate_status(_state(text)) == "validated"
    assert led["requirement_ids"] == ["R1", "R2", "R3"]
    events = [e for e in read_trace(led) if e["node"] == "req_gate"]
    (pages,) = [e for e in events if e["phase"] == "shared_pages"]
    assert pages["pages"] == 0
    assert "OSError" in pages["why"]
    assert "read-only file system" in pages["why"]
    assert events[-1]["phase"] == "exit"


def test_the_architect_is_told_the_requirements_arrive_as_a_note_and_pages() -> None:
    """`architect_design.md` §Your work: the requirements arrive as a hand-off
    note plus pages under `shared/requirements/`; read the index, then each page you design for, with
    `shared_read`, before writing. A shipped input — editing it changes what every run is authored
    against — so the sentence is pinned."""
    text = load_prompt("architect_design")
    work = text.split("## Your work", 1)[1].split("\n## ", 1)[0]
    assert "hand-off note" in work
    assert "`shared/requirements/`" in work
    assert "`requirements.md`" in work
    assert "`shared_read`" in work


#
# Unreadable input.
#


async def test_an_unreadable_payload_returns_a_named_refusal_instead_of_raising(
    tmp_path: Path,
) -> None:
    """The gate must never raise: `FunctionNode` does not catch, and `should_traverse` cannot, so a
    raise here ends the run at `Status.FAILED` with no `escalate` node and no `HALT.md`.

    The refusal names its own halt reason, so `escalate` renders this `detail` as `HALT.md`'s "Why"
    rather than re-deriving a reason from the payload's shape.
    """
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async('{"status": "ok"}', led)

    payload = json.loads(payload_of(result.results["req_gate"]))
    assert payload["halt_reason"] == MALFORMED_PAYLOAD
    assert "could not read a RequirementSet" in payload["detail"]
    assert not (Path(led["run_dir"]) / "requirements.json").exists()
    assert not (Path(led["run_dir"]) / "requirements.md").exists()


async def test_the_refusal_payload_still_reports_unreadable_to_the_edges(tmp_path: Path) -> None:
    """The two halves have to agree. `gate_status` reads `UNREADABLE` for the refusal dict — it
    carries neither `status` nor `requirements`, so `parse_requirement_set` cannot read it either —
    and that is exactly what keeps the three exits exhaustive: the dict routes on
    `requirements_unreadable` and on nothing else."""
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async("no artifact anywhere in this turn", led)
    payload = payload_of(result.results["req_gate"])

    assert gate_status(_state(payload)) == UNREADABLE
    kwargs: dict[str, dict[str, object]] = {"invocation_state": {}}
    assert requirements_unreadable(_state(payload), **kwargs) is True
    assert requirements_validated(_state(payload), **kwargs) is False
    assert requirements_blocked(_state(payload), **kwargs) is False


async def test_an_unreadable_payload_records_its_own_exit_event(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async("nothing here", led)
    event = next(e for e in read_trace(led) if e["node"] == "req_gate")
    assert event["status"] == UNREADABLE
    assert "could not read a RequirementSet" in event["why"]


#
# The narrow guard around the two observational writes. Both are records of work that has already
# succeeded, so neither may cost the run the requirement set it has just validated.
#


async def test_a_failing_document_save_does_not_discard_the_validated_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`write_spec_artifact`'s run-directory half raises, and a gate that died there would throw away
    a validated requirement set — with no `HALT.md` either, since a raising node aborts the graph.
    """
    led = _ledger(tmp_path)

    def explode(*_args: object, **_kwargs: object) -> tuple[Path, None]:
        raise OSError("read-only file system")

    monkeypatch.setattr(req_gate_module, "write_spec_artifact", explode)

    result = await build_req_gate(led).invoke_async(json.dumps(VALIDATED), led)

    assert led["requirement_ids"] == ["R-1"]
    # The note; `gate_status` is what reads it as a validated set.
    assert gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"
    # `requirements.json` was already on disk when the copy failed, so the run keeps its record.
    assert (Path(led["run_dir"]) / "requirements.json").is_file()
    failed = next(e for e in read_trace(led) if e["node"] == "req_gate" and e["phase"] == "failed")
    assert "OSError" in failed["why"]
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "req_gate" and e["phase"] == "exit"
    )
    assert exit_event["requirement_ids"] == ["R-1"]


async def test_a_failing_guidance_record_does_not_discard_the_validated_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of the same guard. `record_guidance` appends to the trace, which a full disk or
    a read-only mount can refuse — and the audit note must never outrank the deliverable."""
    led = _ledger(tmp_path)

    def explode(*_args: object, **_kwargs: object) -> list[str]:
        raise RuntimeError("no space left on device")

    monkeypatch.setattr(req_gate_module, "record_guidance", explode)

    result = await build_req_gate(led).invoke_async(json.dumps(VALIDATED), led)

    assert led["requirement_ids"] == ["R-1"]
    # The note; `gate_status` is what reads it as a validated set.
    assert gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"
    failed = next(e for e in read_trace(led) if e["node"] == "req_gate" and e["phase"] == "failed")
    assert "RuntimeError" in failed["why"]
    assert "no space left on device" in failed["why"]
    assert "requirements.md" in failed["what"]
    # And the run still reaches the exit event the matrix joins on, with no findings to report.
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "req_gate" and e["phase"] == "exit"
    )
    assert exit_event["requirement_ids"] == ["R-1"]
    assert exit_event["guidance_findings"] == []
