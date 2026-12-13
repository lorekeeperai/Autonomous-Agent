"""The guidance mechanism: search Lorekeeper first, fall back to the checked-in steering file.

Each authoring role writes one document — `requirements.md`, `design.md`, `tasks.md` — and each
must first search Lorekeeper for how that document is written *in this organisation*, using the
checked-in steering file only when the search finds nothing specific.

The rule is split across three layers on purpose, and this file tests all three:

1. **The prompt** carries the instruction, the steering file **verbatim** and a finished example
   (`guidance_section`). Verbatim rather than by reference because these roles have no filesystem: the
   authority roles carry `workspace=None` and the `Guardrail` refuses every path, so a steering file
   named but not reproduced is a file the model cannot read.
2. **The schema** makes the report mandatory — tested in `test_contracts.py`.
3. **The gate** checks what code can check (`guidance_findings`) and writes the record to the trace
   (`record_guidance`), so the decision survives the run as a fact rather than as a sentence inside a
   document.

The most load-bearing test here is `test_every_guidance_file_named_in_the_table_exists_on_disk`: the
files are named as repo-relative strings, so renaming one is a change no type checker and no import
can see, and the symptom would be a `FileNotFoundError` at role-construction time on a paid run.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import AUTHORING_ROLES, Settings
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    UserStory,
)
from autonomous_agent.grounding.guidance import (
    REPO_ROOT,
    ROLE_GUIDANCE,
    SPECS_DIR,
    STEERING_DIR,
    example_text,
    guidance_dump,
    guidance_findings,
    guidance_for,
    guidance_section,
    read_repo_file,
    record_guidance,
    steering_text,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.verbosity import verbosity_findings


def _ledger(tmp_path: Path) -> dict[str, Any]:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )
    return new_run(settings, "run-1")


def _record(role: str, **kw: Any) -> GuidanceRecord:
    """A clean, Lorekeeper-sourced record for `role`, before whatever the caller overrides."""
    base: dict[str, Any] = {
        "queries": ["search_spaces: engineering standards", "search_code: requirement template"],
        "sources": ["standards@main::docs.templates.requirements"],
        "fallback_used": False,
        "fallback_file": None,
        "summary": f"the house convention for {guidance_for(role).artifact}",
    }
    base.update(kw)
    return GuidanceRecord(**base)


# --- the table ---------------------------------------------------------------------------------


def test_the_guidance_table_covers_exactly_the_three_authoring_roles() -> None:
    """One entry per authoring role, and no entry for anything else.

    `config.AUTHORING_ROLES` and this table are two statements of the same list, read by different
    modules — `graph.py` wires one node per role, `terminal.py` renders one guidance row per role —
    and a disagreement between them is silent in both directions: a role missing here raises a
    `KeyError` from `guidance_for` while `build_roles` composes its prompt, and a role missing from
    `AUTHORING_ROLES` gets a prompt with guidance in it and no row in `status.md`.

    The Executer is deliberately absent: it authors no document, and its system prompt is one inline
    sentence in `roles/factory.py` rather than a file.
    """
    assert set(ROLE_GUIDANCE) == set(AUTHORING_ROLES)
    assert "executer" not in ROLE_GUIDANCE
    for role, guidance in ROLE_GUIDANCE.items():
        assert guidance.role == role, "the key and the record must agree on the role"


def test_the_three_documents_are_the_run_s_three_deliverables() -> None:
    """The artifact names are joined on by `ledger.SPEC_ARTIFACTS`, so they cannot drift.

    A guidance entry naming `requirements.txt` would produce a role told to write a document
    `write_spec_artifact` refuses by name — a `ValueError` at the gate, after the model call was paid
    for.
    """
    from autonomous_agent.ledger import SPEC_ARTIFACTS

    assert [ROLE_GUIDANCE[role].artifact for role in AUTHORING_ROLES] == list(SPEC_ARTIFACTS)


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
def test_every_guidance_file_named_in_the_table_exists_on_disk(role: str) -> None:
    """**The test that catches a renamed guidance file.**

    Both paths are repo-relative *strings*, so a rename is invisible to mypy, to ruff and to every
    import in the package. Without this test the first symptom would be `read_repo_file` raising
    `FileNotFoundError` inside `build_roles` — on a paid run, after the MCP server was launched, with
    a message about a file rather than about the table that named it.

    Non-empty as well as present: an empty steering file would satisfy `is_file()` and deliver no
    guidance at all, which is precisely the "configured-looking and inert" failure this whole module
    exists to prevent.
    """
    guidance = ROLE_GUIDANCE[role]
    for relative in (guidance.steering_file, guidance.example_file):
        path = REPO_ROOT / relative
        assert path.is_file(), f"{role}: {relative} is named in ROLE_GUIDANCE but not on disk"
        assert path.read_text().strip(), f"{role}: {relative} is empty"
    # And they live where the module's own constants say they do, so a file moved into the package
    # without the constant following is caught too.
    assert (REPO_ROOT / guidance.steering_file).parent == STEERING_DIR
    assert (REPO_ROOT / guidance.example_file).parent == SPECS_DIR


def test_an_unknown_role_is_a_key_error_that_lists_the_roles_that_exist() -> None:
    """Loud, and helpful, because the caller is a typo in `roles/factory.py`, not model output."""
    with pytest.raises(KeyError, match="no authoring guidance for role 'architect_review'"):
        guidance_for("architect_review")


def test_a_missing_guidance_file_raises_rather_than_returning_a_placeholder() -> None:
    """A role built with an empty guidance section looks correctly configured and has no guidance.

    That is the failure the whole module exists to prevent, so `read_repo_file` refuses to paper over
    it. This is import-time-adjacent configuration: failing loudly costs a run that has not started
    yet, while a placeholder costs a run that has — and produces a document nobody can tell was
    written unguided.
    """
    with pytest.raises(FileNotFoundError, match="guidance file"):
        read_repo_file("autonomous_agent/guidance/steering/no-such-guidelines.md")


# --- the prompt section ------------------------------------------------------------------------


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
def test_the_prompt_section_reproduces_the_steering_file_verbatim(role: str) -> None:
    """Verbatim, because the role has no filesystem to go and read it with.

    The authority roles carry `workspace=None` and the `Guardrail` refuses every path they name, so a
    prompt that said "follow `guidance/steering/...`" would be naming a file the model cannot open. The
    whole text is asserted, not a marker sentence: a truncated inlining would still contain the
    heading.
    """
    section = guidance_section(role)
    assert steering_text(role).strip() in section


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
def test_the_prompt_section_reproduces_the_example_document_verbatim(role: str) -> None:
    """The example fixes the *shape* of the document, which is why it is shown in full.

    It is last in the section on purpose — longest and least normative — and it is labelled as an
    unrelated feature, so its subject matter, endpoints and technology choices are not carried over.
    """
    section = guidance_section(role)
    assert example_text(role).strip() in section
    assert "unrelated feature" in section
    assert "Do **not** carry over its subject matter" in section


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
def test_the_prompt_section_tells_the_role_to_search_lorekeeper_first(role: str) -> None:
    """The fallback is only reachable *through* the search, so the search comes first.

    The instruction also has to defeat one specific wrong inference, which is why the sentence about a
    null component result is asserted: a `search_code` miss means the graph has no component by that
    name, never that the organisation has no convention — and a role that read it the other way would
    fall back while organisational guidance sat in a wiki page it never opened.
    """
    guidance = ROLE_GUIDANCE[role]
    section = guidance_section(role)
    assert "**search Lorekeeper**" in section
    assert guidance.subject in section
    assert section.index("**search Lorekeeper**") < section.index("## Fallback guidelines")
    assert "never that the organisation has no convention" in section
    assert guidance.artifact in section


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
def test_the_prompt_section_states_the_exact_fallback_file_string_to_echo_back(role: str) -> None:
    """`guidance_findings` compares `fallback_file` against this string, so the role must be given it.

    Not "the steering file" in prose and not a basename: the check is on the path, so a prompt that
    named the file loosely would produce a finding on every fallback run — reporting a spelling
    difference as a provenance failure, on the branch the pipeline expects to take most often.
    """
    steering_file = ROLE_GUIDANCE[role].steering_file
    section = guidance_section(role)
    assert f"Set `fallback_file` to `{steering_file}`." in section
    # And every field of the record is asked for by name, or a role can satisfy the schema without
    # knowing what any of them mean.
    for field in ("queries", "sources", "fallback_used", "summary"):
        assert f"`{field}`" in section, field


# --- findings ----------------------------------------------------------------------------------


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
def test_a_clean_lorekeeper_sourced_record_yields_no_findings(role: str) -> None:
    """Empty means nothing was wrong with the *report*, which is not "the guidance was good".

    This function deliberately does not try to judge the latter; two things are checkable without a
    model, and both are checked below.
    """
    assert guidance_findings(role, _record(role)) == []


@pytest.mark.parametrize("role", list(AUTHORING_ROLES))
@pytest.mark.parametrize("spelling", ["exact", "absolute", "dot-slash"])
def test_a_fallback_naming_the_right_file_yields_no_findings(role: str, spelling: str) -> None:
    """Compared on the trailing path, not exactly, because three spellings identify one file.

    A model that answers with an absolute path or a `./`-prefixed one has named the right file;
    rejecting that would report a spelling difference as a provenance failure and put a finding on the
    branch the pipeline takes whenever the corpus holds no authoring guidance — which is the normal
    case for a corpus that is a code graph.
    """
    expected = ROLE_GUIDANCE[role].steering_file
    claimed = {
        "exact": expected,
        "absolute": str(REPO_ROOT / expected),
        "dot-slash": f"./{expected}",
    }[spelling]
    record = _record(role, fallback_used=True, fallback_file=claimed, sources=[])
    assert guidance_findings(role, record) == []


def test_a_fallback_naming_another_role_s_steering_file_is_a_finding() -> None:
    """The one thing this check exists to catch: a fallback claim about a file nobody gave the role.

    Another role's steering file is the realistic wrong answer — all three live in the same directory
    and have similar names — and it means the role either read guidance it was not given or invented
    the field. The finding quotes both paths so a human can see which is which.
    """
    wrong = ROLE_GUIDANCE["developer"].steering_file
    record = _record("business", fallback_used=True, fallback_file=wrong, sources=[])
    findings = guidance_findings("business", record)
    assert len(findings) == 1
    assert wrong in findings[0]
    assert ROLE_GUIDANCE["business"].steering_file in findings[0]


def test_no_guidance_record_at_all_is_reported_rather_than_passed() -> None:
    """`None` is reachable — a blocked `RequirementSet` may legitimately have no guidance.

    Reported rather than treated as clean, because the alternative is a run whose `status.md` shows a
    guidance row for every role and says nothing about the one that recorded nothing. `guidance_dump`
    agrees, returning an empty mapping rather than raising.
    """
    assert guidance_findings("business", None) == ["no guidance was recorded for this artifact"]
    assert guidance_dump(None) == {}


def test_guidance_findings_never_raises_for_any_role_and_record_combination() -> None:
    """It is called from three deterministic gates, and a gate that raised would abort the graph.

    `should_traverse` has no exception handling in Strands, and a raise out of a gate body ends the run
    at `Status.FAILED` with no `HALT.md`. The findings are recorded, never fatal — see the module
    docstring for why the traceability rules halt a run and this one only reports.
    """
    records: list[GuidanceRecord | None] = [
        None,
        _record("business"),
        _record("business", fallback_used=True, fallback_file="   ", sources=["x"]),
        _record("business", fallback_used=True, fallback_file="whatever.md", sources=[]),
    ]
    for role in AUTHORING_ROLES:
        for record in records:
            assert isinstance(guidance_findings(role, record), list)


# --- record_guidance: the trace event the run report joins on -----------------------------------


def test_recording_guidance_writes_every_key_the_run_report_reads(tmp_path: Path) -> None:
    """The event is the *only* durable record of a role's grounding, so its shape is a contract.

    `terminal.traceability_matrix`'s neighbouring guidance table reads one row per `ROLE_GUIDANCE`
    role out of these events and prints `**not recorded**` when none exists, so a missing key is a
    blank cell in the deliverable rather than an error. Written by the gate rather than by the role,
    because the gate is the first place the artifact exists as a validated object — a record written by
    the role would be the role's own account of its own grounding.
    """
    ledger = _ledger(tmp_path)
    record = _record("architect_design")
    findings = record_guidance(ledger, "architect_design", record)

    assert findings == []
    events = [e for e in read_trace(ledger) if e["node"] == "guidance"]
    assert len(events) == 1
    assert events[0] == {
        "node": "guidance",
        "phase": "exit",
        "role": "architect_design",
        "artifact": "design.md",
        "queries": list(record.queries),
        "sources": list(record.sources),
        "fallback_used": False,
        "fallback_file": None,
        "summary": record.summary,
        "findings": [],
    }


def test_recording_guidance_returns_the_same_findings_it_wrote(tmp_path: Path) -> None:
    """One computation, two consumers: the trace event and the gate's own exit event.

    They must agree, or `status.md`'s guidance table and the gate's `guidance_findings` field would
    describe the same record differently — and a reader would have no way to tell which was stale.
    """
    ledger = _ledger(tmp_path)
    wrong = ROLE_GUIDANCE["business"].steering_file
    record = _record("developer", fallback_used=True, fallback_file=wrong, sources=[])

    returned = record_guidance(ledger, "developer", record)

    event = next(e for e in read_trace(ledger) if e["node"] == "guidance")
    assert returned == guidance_findings("developer", record)
    assert event["findings"] == returned
    assert len(returned) == 1
    assert event["fallback_used"] is True
    assert event["fallback_file"] == wrong


def test_a_missing_record_is_still_recorded_as_an_event(tmp_path: Path) -> None:
    """A role that recorded nothing must be visible as such, not absent from the trace.

    Absent and clean look identical to a reader of `trace.jsonl`; `fallback_used: null` and a finding
    do not. This is the blocked-requirements path, where `RequirementSet.guidance` is legitimately
    `None`.
    """
    ledger = _ledger(tmp_path)
    findings = record_guidance(ledger, "business", None)
    event = next(e for e in read_trace(ledger) if e["node"] == "guidance")
    assert event["queries"] == []
    assert event["sources"] == []
    assert event["fallback_used"] is None
    assert event["fallback_file"] is None
    assert event["summary"] == ""
    assert event["findings"] == findings == ["no guidance was recorded for this artifact"]


def test_a_guidance_dump_is_json_serialisable(tmp_path: Path) -> None:
    """It reaches the ledger and the run report, and the ledger is Strands' `invocation_state`.

    Strands checkpoints that dict across interrupt/resume, so a value `json.dumps` refuses would fail
    at interrupt time — i.e. exactly when a human is already waiting.
    """
    import json

    dumped = guidance_dump(_record("business"))
    assert set(dumped) == {"queries", "sources", "fallback_used", "fallback_file", "summary"}
    json.dumps(dumped)


# --- the shipped examples obey the rule they state ----------------------------------------------
#
# The three `guidance/specs/*.md` files are inlined verbatim into the authoring prompts, so an example
# longer than the budget its own prompt quotes teaches the opposite of what the prompt says.
# The examples are
# written in the shape `nodes/render.py` renders — that is what the roles are shown them as — so the
# fields can be read back off the document and measured with `verbosity.verbosity_findings`, the same
# instrument the gates report on a live artifact.
#
# The parsers below read only the **budgeted** fields plus whatever the schema requires to construct
# the artifact at all: `guidance` and `blast_radius` are stubbed, integration points and checkbox ticks
# are skipped, because none of them is a field `verbosity_findings` measures. A parse that found nothing
# would pass trivially, so the test asserts the item counts as well.

_LABEL = re.compile(r"^\*\*(?P<label>[^*]+?):\*\*(?P<value>.*)$")
_REQUIREMENT_HEADING = re.compile(r"^### Requirement (?P<id>\S+?):\s*(?P<title>.*)$")
_STORY_HEADING = re.compile(r"^### (?P<id>S[^:\s]*):\s*(?P<title>.*)$")
_BULLET = re.compile(r"^- (?P<text>.+)$")
_NUMBERED = re.compile(r"^(?P<n>\d+)\. (?P<text>.+)$")
_CRITERION_LABEL = re.compile(r"^\*\*[^*]+\*\*\s*")
_TASK_LINE = re.compile(
    r"^- \[[ x]\] (?P<id>[^.]+)\. (?P<title>.+?) — stories (?P<stories>.*?) "
    r"— requirements (?P<requirements>.+)$"
)
_STEP_LINE = re.compile(r"^ {4}(?P<n>\d+)\. (?P<text>.+)$")

_STUB_GUIDANCE = GuidanceRecord(
    queries=["parsed from the shipped example"],
    sources=["autonomous_agent/guidance/specs"],
    fallback_used=False,
    summary="stubbed by the parser: not a field verbosity_findings measures",
)


def _stub_radius() -> BlastRadius:
    return BlastRadius(summary="stubbed by the parser")


def _sections(text: str, heading: re.Pattern[str]) -> list[tuple[re.Match[str], list[str]]]:
    """Every `heading`-matching section of `text`, as its match and the lines under it.

    A `## ` heading closes the current section, so the bullets of `## Guidance` cannot be read as the
    last requirement's or the last story's own list.
    """
    out: list[tuple[re.Match[str], list[str]]] = []
    collecting = False
    for line in text.splitlines():
        match = heading.match(line)
        if match is not None:
            out.append((match, []))
            collecting = True
        elif line.startswith("## "):
            collecting = False
        elif collecting and out:
            out[-1][1].append(line)
    return out


def _labelled(lines: list[str]) -> dict[str, str]:
    """`**Label:** value` lines as `{"label": "value"}`, lower-cased keys, in document order."""
    found: dict[str, str] = {}
    for line in lines:
        match = _LABEL.match(line)
        if match is not None:
            found.setdefault(match["label"].strip().lower(), match["value"].strip())
    return found


def _items_after(lines: list[str], label: str, item: re.Pattern[str] = _BULLET) -> list[str]:
    """The `item`-matching lines following the `**<label>:**` line, blank lines skipped."""
    index = next(
        (
            i
            for i, line in enumerate(lines)
            if (match := _LABEL.match(line)) and match["label"].strip().lower() == label
        ),
        None,
    )
    if index is None:
        return []
    out: list[str] = []
    for line in lines[index + 1 :]:
        if not line.strip():
            if out:
                break
            continue
        match = item.match(line)
        if match is None:
            break
        out.append(match["text"].strip())
    return out


def _overview_of(text: str) -> str:
    """The document's Overview: the body under `## Overview` or `## Introduction`."""
    lines = text.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line in ("## Overview", "## Introduction")), None
    )
    assert start is not None, "the example must carry an Overview section"
    body: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip()


def _parsed_requirements(text: str) -> RequirementSet:
    """The shipped `requirements.md` example, read back as the `RequirementSet` behind it."""
    requirements = [
        Requirement(
            id=match["id"],
            statement=_labelled(lines)["statement"],
            input=_labelled(lines)["input"],
            logic=_labelled(lines)["logic"],
            measurable_output=_labelled(lines)["measurable output"],
            acceptance_criteria=[
                _CRITERION_LABEL.sub("", item)
                for item in _items_after(lines, "acceptance criteria")
            ],
            existing_surfaces=_items_after(lines, "existing surfaces"),
            assumption=_labelled(lines).get("assumption"),
        )
        for match, lines in _sections(text, _REQUIREMENT_HEADING)
    ]
    return RequirementSet(
        status="validated",
        requirements=requirements,
        markdown=_overview_of(text),
        guidance=_STUB_GUIDANCE,
    )


def _description_of(lines: list[str]) -> str:
    """A story's `description`: everything between its `**Depends on:**` and `**Integration points:**`."""
    labels = [(i, _LABEL.match(line)) for i, line in enumerate(lines)]
    start = next(i for i, m in labels if m and m["label"].strip().lower() == "depends on")
    end = next(i for i, m in labels if m and m["label"].strip().lower() == "integration points")
    return "\n".join(lines[start + 1 : end]).strip()


def _parsed_design(text: str) -> Design:
    """The shipped `design.md` example, read back as the `Design` behind it."""
    stories = [
        UserStory(
            id=match["id"],
            title=match["title"].strip(),
            requirement_ids=[
                rid.strip() for rid in _labelled(lines)["requirements"].split(",") if rid.strip()
            ],
            description=_description_of(lines),
            test_plan=_items_after(lines, "test plan", _NUMBERED),
            measurable_done=_labelled(lines)["measurable done"],
        )
        for match, lines in _sections(text, _STORY_HEADING)
    ]
    return Design(
        markdown=_overview_of(text),
        stories=stories,
        guidance=_STUB_GUIDANCE,
        blast_radius=_stub_radius(),
    )


def _parsed_task_plan(text: str) -> TaskPlan:
    """The shipped `tasks.md` example, read back as the `TaskPlan` behind it.

    The checkbox is deliberately not read: `done` is not a budgeted field, and a plan carrying ticks
    without an `Implementation` is one this contract refuses for a reason that has nothing to do with
    how long its steps are. Step lines are read when present (a recorded plan's shape); the
    example shows none and `Task(steps=[])` is
    the authored shape.
    """
    tasks: list[Task] = []
    steps: list[list[str]] = []
    for line in text.splitlines():
        heading = _TASK_LINE.match(line)
        if heading is not None:
            steps.append([])
            tasks.append(
                Task(
                    id=heading["id"].strip(),
                    title=heading["title"].strip().removesuffix(" (optional)"),
                    requirement_ids=[
                        rid.strip()
                        for rid in heading["requirements"].split(",")
                        if rid.strip() and rid.strip() != "none"
                    ],
                )
            )
            continue
        step = _STEP_LINE.match(line)
        if step is not None and steps:
            steps[-1].append(step["text"].strip())
    for task, task_steps in zip(tasks, steps, strict=True):
        task.steps = task_steps
    return TaskPlan(
        markdown=_overview_of(text),
        tasks=tasks,
        guidance=_STUB_GUIDANCE,
        blast_radius=_stub_radius(),
    )


def test_the_shipped_examples_obey_their_own_budgets() -> None:
    """**An example longer than its own budget teaches the opposite of what the prompt says.**

    The prompts quote `verbosity.FIELD_BUDGETS` as the per-field target and then inline these three
    documents verbatim. So the examples are measured with
    the gates' own instrument, and every field is inside the budget its prompt asks for.
    """
    requirements = _parsed_requirements(example_text("business"))
    assert len(requirements.requirements) >= 3, "the example must show several requirements"
    assert all(len(r.acceptance_criteria) >= 2 for r in requirements.requirements)
    assert all(r.existing_surfaces for r in requirements.requirements)
    assert verbosity_findings(requirements) == []

    design = _parsed_design(example_text("architect_design"))
    assert len(design.stories) >= 2, "the example must show several stories"
    assert all(len(s.test_plan) >= 2 for s in design.stories)
    assert verbosity_findings(design) == []

    plan = _parsed_task_plan(example_text("developer"))
    assert len(plan.tasks) >= 4, "the example must show several tasks"
    assert all(task.steps == [] for task in plan.tasks), "a task is its title and its ids: no steps"
    assert verbosity_findings(plan) == []
