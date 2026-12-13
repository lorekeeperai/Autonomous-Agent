"""The mandatory blast-radius step in the two prompts that plan a change to existing code.

The Solutions-Architect and the Developer are the roles that design or plan a change to code that
already exists, and each carries one section, `## Blast radius — a mandatory step`: trace the change
upstream in Lorekeeper, carry the repair of every dependent the change would break as a story or a task
ordered with the change, and record it in `blast_radius`. The Business Agent changes no code and has no
such section.

This is the *prompt* layer of a three-layer rule, on the guidance precedent (`grounding/guidance.py`
module docstring): the schema (`contracts.BlastRadius`, tested in `test_contracts.py`) makes the record
one the role cannot skip and still emit its artifact, and the gates write it to the trace. A prompt
alone is aspirational, so these tests do not pretend otherwise. They check that the instruction is
there exactly once, is concise, names the tools and the fields by their real names, names only tools
the role is actually built with, and reaches the built agent's system prompt — not that a model
follows it.

**This is not a read-only rule.** No prompt imposes a read-only / append-only invariant, and
`test_roles.test_no_prompt_reimposes_the_read_only_rule` guards that. The blast-radius step obliges
the roles to *find* the dependents and *carry the repair*; it
forbids nothing. The last test here calls that guard, so the two cannot drift apart.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.grounding.guidance import example_text
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    LOREKEEPER_READ_TOOLS,
)
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import build_roles, load_prompt
from tests.unit import test_roles

HEADING = "## Blast radius — a mandatory step"
CLOSING = "You may change any existing code. You may not leave what depends on it broken."

#: The roles that plan a change to existing code, each with the Lorekeeper scope it is built with.
ROLE_SCOPES: dict[str, frozenset[str]] = {
    "architect_design": AUTHORITY_TOOLS,
    "developer": DEVELOPER_TOOLS,
}

#: Every Lorekeeper tool name a prompt could plausibly cite: the eight read tools this product scopes,
#: plus the two the server exposes that no role holds. A backticked token from this set inside the
#: section is a tool the role is being told to call, so it had better be one the role can call.
LOREKEEPER_TOOL_NAMES = LOREKEEPER_READ_TOOLS | {"get_document", "search_docs"}

#: What the step must name: the three traversal tools and the fields of the record it fills in.
REQUIRED_NAMES = (
    "trace_dependencies",
    "find_call_chain",
    "get_file_components",
    "blast_radius",
    "changed",
    "traced",
    "impacts",
    "repaired_by",
)


def _section(text: str) -> str:
    """The blast-radius section of a prompt: its heading to the next `## ` heading, or to the end."""
    start = text.index(HEADING)
    after = text[start + len(HEADING) :]
    following = re.search(r"^## ", after, flags=re.MULTILINE)
    return HEADING + (after if following is None else after[: following.start()])


def _collapsed(text: str) -> str:
    """Whitespace-collapsed, because the prompt files are hard-wrapped and a sentence spans lines."""
    return " ".join(text.split())


def _settings(tmp_path: Path) -> Settings:
    """Both configuration sources pinned, so `implement_code` is decided here (see `test_roles`)."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "0",
        }
    )


class Built(NamedTuple):
    """One `build_roles` result plus the settings and ledger it was built against."""

    settings: Settings
    ledger: dict[str, Any]
    roles: Any


# Module-scoped for the same reason `test_roles.plan_only` is: `build_roles` constructs one
# `BedrockModel` per role at ~0.7-1.7 s each, and the one test that reads it only reads prompts.
@pytest.fixture(scope="module")
def plan_only(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """The default shape of a run: three roles, no Executer, no write tool."""
    tmp_path = tmp_path_factory.mktemp("plan-only")
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    return Built(settings, ledger, roles)


def test_both_role_prompts_carry_the_mandatory_blast_radius_step() -> None:
    """Once each, by its exact heading, naming the tools and the fields by their real names.

    Exactly once: a second copy would be two instructions that can drift apart. The names are asserted
    backticked because that is how the prompts cite a tool or a field, and a step that paraphrased
    `trace_dependencies` as "trace the dependencies" would leave the model to guess which of the eight
    tools was meant. The closing sentence is the whole rule in one line, and it is what distinguishes
    this step from a read-only rule: it grants, then obliges.
    """
    for role in ROLE_SCOPES:
        text = load_prompt(role)
        assert text.count(HEADING) == 1, f"{role}: the heading must appear exactly once"
        section = _section(text)
        for name in REQUIRED_NAMES:
            assert f"`{name}`" in section, f"{role}: the step must name `{name}`"
        assert CLOSING in _collapsed(section), f"{role}: the closing sentence is missing"

    business = load_prompt("business")
    assert HEADING not in business, "the Business Agent changes no code and has no such step"
    assert "`blast_radius`" not in business, "RequirementSet has no blast_radius field"


def test_the_step_is_concise() -> None:
    """Concise and firm: the section is bounded, heading to the next heading.

    Twenty-five lines is the ceiling, not the target. A
    step that grew past this would be a step a model skims, and the schema is the layer that catches a
    skipped step, not more prose.
    """
    for role in ROLE_SCOPES:
        lines = _section(load_prompt(role)).strip().splitlines()
        assert len(lines) <= 25, f"{role}: the blast-radius step is {len(lines)} lines"


def test_the_developer_is_told_to_start_from_the_architects_record() -> None:
    """The two sections are the same three steps at two granularities, and each names its own unit.

    The architect traces at component level and repairs with a *story*; the Developer starts from that
    record ("your starting point, not your conclusion"), traces again at *file* level, and repairs with
    a *task*. `repaired_by` must name an id of the same artifact, so a Developer told to name a story
    would emit an id `TaskPlan` refuses — the vocabulary is asserted per role, both ways.
    """
    architect = _collapsed(_section(load_prompt("architect_design")))
    developer = _collapsed(_section(load_prompt("developer")))

    assert "starting point" in developer
    assert "not your conclusion" in developer
    assert "each file" in developer, "the Developer works at file level"

    assert "story `repaired_by`" in architect
    assert "task `repaired_by`" not in architect
    assert "task `repaired_by`" in developer
    assert "story `repaired_by`" not in developer


def test_the_step_names_only_tools_the_role_holds() -> None:
    """A step that named a tool outside the role's scope would be an instruction it cannot follow.

    The three traversal tools this step relies on are in `DEVELOPER_TOOLS`, so the step is followable.
    The two scopes are the same set and may diverge (three names for two sets, deliberately), which is
    why each section is checked against its own role's scope rather than against the union.
    """
    for role, scope in ROLE_SCOPES.items():
        section = _section(load_prompt(role))
        cited = {t for t in re.findall(r"`([a-z_]+)`", section) if t in LOREKEEPER_TOOL_NAMES}
        assert cited, f"{role}: the step names no Lorekeeper tool at all"
        outside = sorted(cited - scope)
        assert not outside, f"{role}: the step names tools the role is not built with: {outside}"


def test_the_section_reaches_the_built_agents_system_prompt(plan_only: Built) -> None:
    """Asserted on the composed prompt, not the file, because the file is not what the model reads.

    `_authoring_prompt` is the one place the role file and the guidance are joined; this proves the
    section survives that composition intact for the two roles that have it and is absent for the one
    that does not. Whole section, not the heading alone: a truncated inlining would still carry the
    heading.
    """
    for role in ROLE_SCOPES:
        agent = getattr(plan_only.roles, role)
        prompt = agent.system_prompt or ""
        assert prompt.count(HEADING) == 1, role
        assert _section(load_prompt(role)) in prompt, f"{role}: the section is not intact"
    assert HEADING not in (plan_only.roles.business.system_prompt or "")


def test_the_example_documents_show_a_blast_radius_section() -> None:
    """The shipped examples fix the *shape* of the document, so the shape must include the section.

    The roles are told to "follow its structure, its section order" (`guidance_section`), and a step
    that asked for a `## Blast radius` section the example did not have would be asking for a section
    with no precedent. It is a section of a real document, not a copy of the instruction: the prompt
    heading must not appear in it, and it says what was traced.
    """
    for role in ROLE_SCOPES:
        example = example_text(role)
        headings = re.findall(r"^## Blast radius\s*$", example, flags=re.MULTILINE)
        assert len(headings) == 1, f"{role}: the example must carry one `## Blast radius` section"
        assert HEADING not in example, f"{role}: the example is a document, not the prompt"
        start = example.index("## Blast radius")
        body = example[start:]
        following = re.search(r"^## ", body[len("## Blast radius") :], flags=re.MULTILINE)
        if following is not None:
            body = body[: len("## Blast radius") + following.start()]
        assert "trace" in body.lower(), f"{role}: the example section must say what was traced"
        assert "`blast_radius`" in body, f"{role}: the example section must name the record"


def test_the_read_only_rule_is_still_gone() -> None:
    """The blast-radius step is not a read-only rule, and the guard against that rule passes.

    Called rather than duplicated so the two tests can never disagree about which words are banned.
    """
    test_roles.test_no_prompt_reimposes_the_read_only_rule()


#: The operator documents that must state the rule, each read from the repository root.
OPERATOR_DOCS = ("docs/operator-guide.md", "docs/architecture.md", "docs/gotchas.md")


def _paragraphs(text: str) -> list[str]:
    """Blank-line-separated blocks, whitespace-collapsed - a list bullet or a fenced flow block is one."""
    return [_collapsed(block) for block in re.split(r"\n\s*\n", text) if block.strip()]


def test_the_operator_docs_state_the_blast_radius_rule_and_what_it_is_not() -> None:
    """`docs/architecture.md` and `docs/gotchas.md` state the rule.

    A documentation scan: `docs/architecture.md` names the step *beside* the tool it rests on (one
    paragraph carrying both "blast radius" and `trace_dependencies`, so the mention is the rule and not
    a passing word); it names the `blast_radius` trace kind and the `DEVELOPER_TOOLS` scope it
    documents; `docs/gotchas.md` names `repaired_by`, the field whose refusal costs a re-emission. It
    does not judge the prose.
    """
    root = Path(__file__).resolve().parents[2]
    docs = {name: (root / name).read_text(encoding="utf-8") for name in OPERATOR_DOCS}

    architecture = docs["docs/architecture.md"]
    beside = [
        p
        for p in _paragraphs(architecture)
        if "blast radius" in p.lower() and "trace_dependencies" in p
    ]
    assert (
        beside
    ), "docs/architecture.md: no paragraph names the blast radius beside `trace_dependencies`"

    assert (
        "`blast_radius`" in architecture
    ), "architecture.md must name the `blast_radius` trace kind"
    assert "`DEVELOPER_TOOLS`" in architecture, "architecture.md must name the Developer's scope"

    assert "`repaired_by`" in docs["docs/gotchas.md"], "gotchas.md must name `repaired_by`"
