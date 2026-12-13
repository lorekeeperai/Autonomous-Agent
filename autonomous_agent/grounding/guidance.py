"""Where an authoring role's guidance comes from, and what it must report about it.

Each of the three authoring roles writes one document — `requirements.md`, `design.md`, `tasks.md` —
and each is required to **search Lorekeeper first** for how that document is written in this
organisation: conventions, templates, house standards, API and code examples, whatever the corpus
holds. Only when that search finds nothing specific does the role fall back to the checked-in
steering file under `autonomous_agent/guidance/steering/`.

Three things make that rule real rather than aspirational, and they are split across three layers on
purpose:

1. **The prompt** carries the instruction, the fallback file **verbatim**, and an example of the
   finished document (`guidance_section`). Verbatim rather than by reference because a role has no
   filesystem: the authority roles carry `workspace=None` and the Guardrail refuses every path, so a
   steering file named but not reproduced is a file the model cannot read.
2. **The schema** makes the report mandatory: `contracts.GuidanceRecord` is a required field of every
   authoring artifact, its `queries` list is `min_length=1`, and guidance claimed from Lorekeeper
   must be attributed. A role cannot emit an artifact while staying silent about what it searched.
3. **The gate** checks what code can check (`guidance_findings`) and records the record in the trace,
   so the decision survives the run as a fact rather than as a sentence inside a document.

**Findings are recorded, not fatal.** A role that names the wrong fallback filename has still very
likely written a good document, and halting a paid run over a mislabelled provenance field would
trade the deliverable for the audit trail. The traceability rules — every requirement covered, every
task traced — are the ones that halt; this one reports. See `nodes.req_gate`, `nodes.design_gate` and
`nodes.task_gate`, which all call `record_guidance`.

**A note on prompt size.** Inlining the steering file
and the example document takes a role's system prompt from ~620-900 tokens to several thousand. That
is a cost per uncached call and a gain thereafter: Bedrock declines to cache a prefix below a
model-dependent minimum (512 tokens on `us.anthropic.claude-opus-5`, 1,024 on Opus 4.8 / Sonnet 5,
4,096 on Opus 4.6 and Haiku 4.5) with no error at all, and the bare role prompts clear none of the
higher thresholds. These do.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import GuidanceRecord
from autonomous_agent.ledger import RunLedger, append_trace

#: The installed package directory, and the root that repo-relative paths below resolve against.
#: `PACKAGE_DIR.parent` is the checkout in a source tree and `site-packages/` under a wheel, and the
#: paths are spelled `autonomous_agent/guidance/...` so both resolve correctly.
PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent

GUIDANCE_DIR = PACKAGE_DIR / "guidance"
STEERING_DIR = GUIDANCE_DIR / "steering"
SPECS_DIR = GUIDANCE_DIR / "specs"


@dataclass(frozen=True)
class RoleGuidance:
    """One authoring role's document, its Lorekeeper search subject, and its fallbacks."""

    role: str
    #: The file this role produces, e.g. `requirements.md`.
    artifact: str
    #: What to ask Lorekeeper for, in the role's own terms. Quoted into the prompt.
    subject: str
    #: The steering file used when Lorekeeper holds nothing specific, repo-relative. This exact
    #: string is what the role is told to echo in `GuidanceRecord.fallback_file`.
    steering_file: str
    #: A finished example of `artifact`, repo-relative. Shown for shape, never as content to copy.
    #: The shape is the gate's to render (`nodes/render.py`); the role reads the
    #: example for the level of detail its structured fields must carry.
    example_file: str


ROLE_GUIDANCE: dict[str, RoleGuidance] = {
    "business": RoleGuidance(
        role="business",
        artifact="requirements.md",
        subject=(
            "how high-level requests are turned into business/product requirements here — "
            "requirement templates, acceptance-criteria notation, definition-of-ready checklists, "
            "glossary and naming conventions, existing requirement or specification documents for "
            "comparable features, and the product conventions the organisation already follows"
        ),
        steering_file="autonomous_agent/guidance/steering/product-requirements-guidelines.md",
        example_file="autonomous_agent/guidance/specs/requirements.md",
    ),
    "architect_design": RoleGuidance(
        role="architect_design",
        artifact="design.md",
        subject=(
            "how design documents are written here — design templates and required sections, "
            "architecture and API conventions, error-handling and validation standards, testing "
            "strategy expectations, existing design documents for comparable features, and the "
            "engineering considerations and best practices this codebase already follows"
        ),
        steering_file="autonomous_agent/guidance/steering/engineering-design-guidelines.md",
        example_file="autonomous_agent/guidance/specs/design.md",
    ),
    "developer": RoleGuidance(
        role="developer",
        artifact="tasks.md",
        subject=(
            "how implementation work is planned and written here — task-list conventions, coding "
            "standards, type-hint and validation idioms, the layout and module boundaries of the "
            "code being changed, the APIs and code examples the tasks will build against, test "
            "tooling and coverage expectations, and the definition of done"
        ),
        steering_file="autonomous_agent/guidance/steering/engineering-implementation-guidelines.md",
        example_file="autonomous_agent/guidance/specs/tasks.md",
    ),
}

_TRACE_NODE = "guidance"

#: The heading under which the design's guidance page carries the run's answer for the stories'
#: Developers, and the one entry a child that was handed it writes in its
#: record's `queries` in place of a search it did not run. The page's path is spelled here because
#: this module is below `nodes.shared_pages`; a test pins the two equal.
HANDED_HEADING = "## How tasks are written here: resolved for this run"
HANDED_QUERY = "handed: design/guidance.md"


def guidance_for(role: str) -> RoleGuidance:
    try:
        return ROLE_GUIDANCE[role]
    except KeyError:
        known = ", ".join(sorted(ROLE_GUIDANCE))
        raise KeyError(f"no authoring guidance for role {role!r}; known roles: {known}") from None


def read_repo_file(relative: str) -> str:
    """Read a repo-relative file shipped with the package.

    Raises `FileNotFoundError` rather than returning a placeholder: a role built with an empty
    fallback section would look correctly configured and silently have no guidance at all, which is
    the exact failure the whole module exists to prevent. This is import-time-adjacent configuration,
    so failing loudly costs a run that has not started yet.
    """
    path = REPO_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"guidance file {relative!r} is missing from the package at {path}")
    return path.read_text(encoding="utf-8")


def steering_text(role: str) -> str:
    return read_repo_file(guidance_for(role).steering_file)


def example_text(role: str) -> str:
    return read_repo_file(guidance_for(role).example_file)


def guidance_section(role: str, *, child: bool = False, steering: str | None = None) -> str:
    """The block appended to an authoring role's system prompt.

    `steering` is the fallback text to reproduce in place of the whole
    steering file - a fan-out child's is the file's sections that hold for any toolchain
    (`roles/factory.child_fallback_guidelines`) - and the sentence introducing it then says "the
    parts of" the file, not its contents in full. `None` reproduces the whole file.

    A child's block opens with one sentence: when the design's guidance
    page carries the run's answer (`HANDED_HEADING`, `guidance_answer`), the search is not
    repeated and the record is written from the page; without the section the block applies whole.

    `child=True` is the block of a fan-out child - the search instruction names
    only the lookups a child holds, and the example document is left out: a child writes one story's
    fields, the pipeline merges and renders the document, and `## What you emit` already says what
    each field holds.

    Instruction, then the fallback file verbatim, then the example document verbatim. The order is
    deliberate: the search comes first because the fallback is only reachable through it, and the
    example comes last because it is the longest and the least normative — it fixes the *shape* of
    the document, not its content. The gates render the three documents from the
    structured fields (`nodes/render.py`), so the example is introduced as a document of the kind
    the gate renders — the role authors its Overview in `markdown` and the fields the rest is rendered
    from, and reads the example for the level of detail those fields must carry.
    """
    guidance = guidance_for(role)
    # A child whose design page settles the question does not search again.
    handed = (
        f"When `design/guidance.md` has a section `{HANDED_HEADING}`, that section is the result "
        "of the search below for this run: do not run it again, follow the section and write "
        "your `guidance` field as it says. Without that section:\n\n"
        if child
        else ""
    )
    start = (
        "Start broad and narrow down: `search_spaces` to see what is indexed, then `search_code` "
        "and `get_component` for the concrete conventions and examples."
        if child
        else (
            "Start broad and narrow down: `list_repositories` and `search_spaces` to see what is "
            "indexed, `get_space_overview` for a space that looks like it holds standards or "
            "documentation, then `search_code` and `get_component` for the concrete conventions and "
            "examples."
        )
    )
    example = (
        ""
        if child
        else (
            f"\n\n## Example `{guidance.artifact}` — `{guidance.example_file}`\n\n"
            f"This is a finished, well-formed `{guidance.artifact}` for an unrelated feature — a document "
            f"of the kind the gate renders from your structured fields. You do not write this document: "
            f"you author its Overview in `markdown` and the fields the rest is rendered from, so read it "
            f"for the level of detail those fields must carry, not as a template to reproduce in prose. "
            f"Do **not** carry over its subject matter, its endpoints or its technology choices — those "
            f"come from the requirements you were given and from what Lorekeeper says about the services "
            f"you are changing.\n\n"
            f"{example_text(role)}"
        )
    )
    reproduced = (
        f"the contents of `{guidance.steering_file}`, given here in full"
        if steering is None
        else f"the parts of `{guidance.steering_file}` that hold whatever the run builds with, given here"
    )
    return (
        f"# Authoring guidance for `{guidance.artifact}`\n\n"
        f"{handed}"
        f"Before you write anything, **search Lorekeeper** for {guidance.subject}.\n\n"
        f"{start} Guidance lives in wiki pages, README and CONTRIBUTING files, existing "
        f"specification documents and tickets as often as in code, so do not stop at a component "
        f"search that returns nothing — a null result from a component graph means the graph has no "
        f"component by that name, never that the organisation has no convention.\n\n"
        f"**If, and only if, that search finds nothing specific to authoring "
        f"`{guidance.artifact}`, follow the fallback guidelines reproduced below** — they are "
        f"{reproduced} because you have no "
        f"filesystem. Organisational guidance you *do* find wins over them wherever the two differ; "
        f"where it is silent, they still apply.\n\n"
        f"Record what you did in your artifact's `guidance` field, honestly and specifically:\n"
        f"- `queries` — the Lorekeeper searches you actually ran.\n"
        f"- `sources` — where the guidance you followed came from: component ids, space ids, page "
        f"titles, file paths. Required unless you fell back.\n"
        f"- `fallback_used` — true only when Lorekeeper held nothing specific and you followed the "
        f"guidelines below. Set `fallback_file` to `{guidance.steering_file}`.\n"
        f"- `summary` — what the guidance said, so a reader can see what shaped this document "
        f"without re-running your searches.\n\n"
        f"## Fallback guidelines — `{guidance.steering_file}`\n\n"
        f"{steering_text(role) if steering is None else steering}{example}\n"
    )


def guidance_answer(
    record: GuidanceRecord | None, *, page: str, role: str = "developer"
) -> list[str] | None:
    """The run's answer to "how is `role`'s document written here", from the design's own guidance
    record - or `None` when that record does not settle it.

    The Architect makes the search for authoring guidance before the fan-out children and records
    the outcome on `page`, which every child is told to read. So a record that **fell back** is
    the answer: the store holds no
    authoring guidance, the search is not repeated per story, and the child's own record says the
    answer was handed (`HANDED_QUERY`). A record that names organisational sources settles nothing
    for another document - the store holds guidance, and what it says about tasks is still to be
    looked up - so it hands nothing and every child searches. Soft: nothing refuses a
    child that searches anyway.
    """
    if record is None or not record.fallback_used:
        return None
    steering = guidance_for(role).steering_file
    artifact = guidance_for(role).artifact
    return [
        (
            "The Architect searched the knowledge store for how documents are written here and it "
            f"held nothing specific (the record above). That is this run's answer for `{artifact}` "
            "too: make no search for task-list conventions, coding standards or a definition of "
            "done, and follow the fallback guidelines in your brief and the conventions of the "
            "code you change, read from that code."
        ),
        (
            f"Write your plan's `guidance` from this page: `queries` holds `{HANDED_QUERY}` and "
            "only the lookups you did run, `fallback_used` is true, `fallback_file` is "
            f"`{steering}`, `sources` names the code whose conventions you followed, and "
            "`summary` is one sentence."
        ),
    ]


def guidance_findings(role: str, record: GuidanceRecord | None) -> list[str]:
    """What code can check about a role's guidance report, as human-readable findings.

    Empty means nothing was wrong with the *report* — which is not the same as the guidance having
    been good, and this deliberately does not try to judge that. Two things are checkable without a
    model: that a fallback claim names the file the role was actually given, and that a role which
    claims organisational guidance cited something. The second is already a schema rule, and is
    repeated here so a `None` record (a blocked run, or an artifact without this field)
    is reported rather than silently passed.

    Never raises. Callers record the findings in the trace; see the module docstring for why they are
    not fatal.
    """
    if record is None:
        return ["no guidance was recorded for this artifact"]
    findings: list[str] = []
    expected = guidance_for(role).steering_file
    if record.fallback_used:
        claimed = (record.fallback_file or "").strip()
        # Compared on the trailing path rather than exactly: a model that answers with an absolute
        # path or a `./`-prefixed one has identified the right file, and rejecting that would report
        # a spelling difference as a provenance failure.
        if not (claimed == expected or claimed.endswith(expected) or expected.endswith(claimed)):
            findings.append(
                f"fallback_used is true but fallback_file is {record.fallback_file!r}, "
                f"not this role's steering file {expected!r}"
            )
    elif not record.sources:
        findings.append("fallback_used is false but no source was named for the guidance followed")
    return findings


def record_guidance(ledger: RunLedger, role: str, record: GuidanceRecord | None) -> list[str]:
    """Write one role's guidance report to the trace, and return the findings against it.

    Called by the deterministic gate that reads the role's artifact, rather than by the role itself:
    the gate is the first place the artifact exists as a validated object, and a record written by
    the role would be the role's own account of its own grounding.
    """
    findings = guidance_findings(role, record)
    append_trace(
        ledger,
        {
            "node": _TRACE_NODE,
            "phase": "exit",
            "role": role,
            "artifact": guidance_for(role).artifact,
            "queries": list(record.queries) if record else [],
            "sources": list(record.sources) if record else [],
            "fallback_used": bool(record.fallback_used) if record else None,
            "fallback_file": record.fallback_file if record else None,
            "summary": record.summary if record else "",
            "findings": findings,
        },
    )
    return findings


def guidance_dump(record: GuidanceRecord | None) -> dict[str, Any]:
    """A JSON-serializable view of a guidance record, for the ledger and the run report."""
    if record is None:
        return {}
    return record.model_dump()
