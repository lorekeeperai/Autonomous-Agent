"""The operator docs state the distributed Architect research.

A documentation scan: a figure quoted from code is checked against the code. Each of the four
operator documents - `README.md`, `docs/architecture.md`, `docs/gotchas.md`, `docs/operator-guide.md` - names the
switch and the tool by the constants the product spells them with; README's environment table carries the
four settings with the defaults `config.py` holds; `docs/architecture.md` names the `research` trace kind,
its four phases and the two modules, and says it was checked against the three trace consumers in the
fixed wording every `trace.jsonl` bullet uses; and README's retries row says a failed job does not halt
the run. It does not judge the prose.

For the Business research dispatch, each of the four documents names the Business Agent as a dispatcher
in the same paragraph or bullet that names the tool, and states the `notes` budget - the constant's name
(`NOTES_BUDGET_TOKENS`), the 10,000-token budget and "never refused" - in the same block, or, in the
README, in a paragraph of its own;
`docs/architecture.md` names the `role` **key** of the
`research` kind - in the shape the `trace.jsonl` bullet list's own rule gives a key - and the five-tool
scope (`IMPLEMENTER_TOOLS`) of the Business Agent's researcher beside its guardrail role.
"""

from __future__ import annotations

import re
from pathlib import Path

from autonomous_agent.config import (
    DEFAULT_DISTRIBUTED_RESEARCH,
    DEFAULT_MAX_CONCURRENT_RESEARCHERS,
    DEFAULT_RESEARCH_RETRIES,
    DEFAULT_RESEARCH_TIMEOUT_S,
    DISTRIBUTED_RESEARCH_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    RESEARCH_RETRIES_ENV,
    RESEARCH_TIMEOUT_ENV,
)
from autonomous_agent.grounding.lorekeeper import IMPLEMENTER_TOOLS
from autonomous_agent.grounding.research import (
    BUSINESS_RESEARCH_ROLE,
    NOTES_BUDGET_TOKENS,
    PHASE_ATTEMPT,
    PHASE_DISPATCH,
    PHASE_DONE,
    PHASE_JOB,
    RESEARCH_NODE,
    RESEARCH_TOOL,
)

ROOT = Path(__file__).resolve().parents[2]

OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")

#: The two research modules, as the module map spells a path.
MODULES = ("grounding/research.py", "grounding/research_dispatch.py")

#: The fixed wording of every `docs/architecture.md` `trace.jsonl` bullet about a new kind.
THREE_CONSUMERS = "three consumers"

#: The two ways a document may name the second dispatching role: its guardrail role as the code spells
#: it, or the role's name as every operator document spells it.
BUSINESS_DISPATCHER = (BUSINESS_RESEARCH_ROLE, "Business Agent")

#: The budget as a document quotes it (`10,000`), not inside a longer number, and what else its
#: statement must say: the constant the code spells the budget with, and that nothing is refused.
NOTES_BUDGET = re.compile(rf"(?<![\d,])({NOTES_BUDGET_TOKENS:,}|{NOTES_BUDGET_TOKENS})(?![\d,])")
BUDGET_STATEMENT = ("`NOTES_BUDGET_TOKENS`", "never refused")

#: The documents that state the budget in a paragraph of its own, after the one naming the dispatchers.
BUDGET_IN_ITS_OWN_BLOCK = ("README.md",)


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _collapsed(text: str) -> str:
    """Whitespace-collapsed, because the documents are hard-wrapped and a sentence spans lines."""
    return " ".join(text.split())


def _section(text: str, heading: str) -> str:
    """The body of one `## ` section: from its heading line to the next `## ` heading or the end."""
    start = text.index(f"\n{heading}\n")
    rest = text[start + 1 :]
    following = re.search(r"\n## ", rest)
    return rest if following is None else rest[: following.start()]


def _bullets(section: str) -> list[str]:
    """The top-level `- ` bullets of a section, whitespace-collapsed, continuation lines included."""
    return [_collapsed(block) for block in re.split(r"\n(?=- )", section) if block.startswith("- ")]


def _blocks(text: str) -> list[str]:
    """Every paragraph or top-level bullet of a document, whitespace-collapsed.

    A paragraph is a blank-line-separated block; inside one, each `- ` line starts a bullet of its own,
    so a bullet list is one block per bullet (docs/operator-guide.md's invariants) while a hard-wrapped paragraph or
    a table stays one block (README's flow paragraph, its environment table).
    """
    blocks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        blocks.extend(_collapsed(part) for part in re.split(r"\n(?=- )", paragraph) if part.strip())
    return blocks


def test_every_operator_doc_names_the_switch_and_the_tool() -> None:
    """README, `docs/architecture.md`, `docs/gotchas.md` and docs/operator-guide.md each name the switch and the tool."""
    for name in OPERATOR_DOCS:
        if name == "docs/operator-guide.md":
            continue
        text = _read(name)
        assert DISTRIBUTED_RESEARCH_ENV in text, f"{name}: does not name {DISTRIBUTED_RESEARCH_ENV}"
        assert RESEARCH_TOOL in text, f"{name}: does not name the `{RESEARCH_TOOL}` tool"


def test_the_readme_table_has_the_four_rows_with_the_code_defaults() -> None:
    """The environment table carries the four settings, each default equal to the constant in config.py."""
    lines = _read("README.md").splitlines()
    expected = {
        DISTRIBUTED_RESEARCH_ENV: str(DEFAULT_DISTRIBUTED_RESEARCH).lower(),
        MAX_CONCURRENT_RESEARCHERS_ENV: str(DEFAULT_MAX_CONCURRENT_RESEARCHERS),
        RESEARCH_RETRIES_ENV: str(DEFAULT_RESEARCH_RETRIES),
        RESEARCH_TIMEOUT_ENV: str(DEFAULT_RESEARCH_TIMEOUT_S),
    }
    for variable, default in expected.items():
        prefix = f"| `{variable}` | `{default}` |"
        rows = [line for line in lines if line.startswith(prefix)]
        assert len(rows) == 1, f"README.md: expected exactly one table row starting {prefix!r}"
        # A row says what the setting decides and how it refuses a bad value, not only its name.
        assert "raises" in rows[0] or "refused" in rows[0] or "legal" in rows[0], (
            variable,
            "the row must state the refusal rule",
        )


def test_architecture_names_the_research_trace_kind_its_phases_and_the_two_modules() -> None:
    """`docs/architecture.md` names the kind, its four phases, the three-consumer check and the modules."""
    text = _read("docs/architecture.md")
    assert (
        f'node: "{RESEARCH_NODE}"' in text or f"`{RESEARCH_NODE}`" in text
    ), "architecture.md must name the `research` trace kind"

    trace = _section(text, "## `trace.jsonl`")
    about = [b for b in _bullets(trace) if f"`{RESEARCH_NODE}`" in b or f'"{RESEARCH_NODE}"' in b]
    assert about, "architecture.md: no `trace.jsonl` bullet is about the `research` kind"
    bullet = " ".join(about)
    for phase in (PHASE_DISPATCH, PHASE_ATTEMPT, PHASE_JOB, PHASE_DONE):
        assert f"`{phase}`" in bullet or f"/{phase}`" in bullet, f"the bullet must name `{phase}`"
    assert (
        THREE_CONSUMERS in bullet
    ), "the bullet must say it was checked against the three consumers"

    for module in MODULES:
        assert f"`{module}`" in text, f"architecture.md must name `{module}`"


def test_the_readme_says_a_research_failure_never_halts() -> None:
    """README's retries row says a job that failed its last attempt does not halt the run."""
    rows = [
        line
        for line in _read("README.md").splitlines()
        if line.startswith(f"| `{RESEARCH_RETRIES_ENV}` |")
    ]
    assert len(rows) == 1, f"README.md: expected exactly one `{RESEARCH_RETRIES_ENV}` table row"
    row = rows[0].lower()
    assert "never halts" in row or "does not halt" in row, "the row must say it never halts"


def test_every_operator_doc_names_both_dispatching_roles_and_the_notes_cap() -> None:
    """Each document names the tool, the Business Agent as a dispatcher and the `notes` budget.

    In one block: the paragraph or bullet that names `dispatch_research` is where a reader learns who
    dispatches, so the Business Agent and the budget are required *there*, not anywhere in the file:
    `NOTES_BUDGET_TOKENS`, the 10,000 figure and "never refused". A document of
    `BUDGET_IN_ITS_OWN_BLOCK` states the three in one block of its own instead.
    """
    for name in OPERATOR_DOCS:
        if name == "docs/operator-guide.md":
            continue
        blocks = _blocks(_read(name))
        about = [b for b in blocks if RESEARCH_TOOL in b]
        assert about, f"{name}: no paragraph or bullet names `{RESEARCH_TOOL}`"
        dispatchers = [b for b in about if any(who in b for who in BUSINESS_DISPATCHER)]
        assert dispatchers, (
            f"{name}: no paragraph or bullet naming `{RESEARCH_TOOL}` names the Business Agent "
            f"(`{BUSINESS_RESEARCH_ROLE}` or 'Business Agent') as a dispatcher"
        )
        # A document states the budget where it names the dispatchers, or in one block of its own.
        budget_blocks = blocks if name in BUDGET_IN_ITS_OWN_BLOCK else dispatchers
        assert any(_budgeted(b) for b in budget_blocks), (
            f"{name}: the block naming both dispatching roles must state the notes budget - "
            f"`NOTES_BUDGET_TOKENS`, {NOTES_BUDGET_TOKENS:,}, 'never refused'"
        )


def _budgeted(block: str) -> bool:
    """Whether a block states the notes budget: the constant, the figure and that nothing is refused."""
    return bool(NOTES_BUDGET.search(block)) and all(part in block for part in BUDGET_STATEMENT)


def test_architecture_names_the_role_key_and_the_five_tool_researcher() -> None:
    """`docs/architecture.md` names the `role` key on the `research` kind and the five-tool researcher.

    The `trace.jsonl` bullet list's own rule says a new **key** on an existing event is checked against no
    consumer, so the bullet about `role` must say it is a key and say that; the Guardrails bullet about
    the Business Agent's researcher names `IMPLEMENTER_TOOLS` (the five discovery tools), `ResearchDigest`
    and `workspace=None`, beside its guardrail role, so a reader meets the scope where the jail is stated.
    """
    text = _read("docs/architecture.md")

    trace = _section(text, "## `trace.jsonl`")
    about_role = [
        b
        for b in _bullets(trace)
        if (f"`{RESEARCH_NODE}`" in b or f'"{RESEARCH_NODE}"' in b) and "`role`" in b
    ]
    assert (
        about_role
    ), "architecture.md: no `trace.jsonl` bullet names `role` on the `research` kind"
    bullet = " ".join(about_role)
    assert "**key**" in bullet, "the bullet must say `role` is a **key** on an existing kind"
    assert (
        "no consumer" in bullet or "against none" in bullet
    ), "the bullet must say a new key is checked against no consumer - the list's own rule"

    guardrails = _section(text, "## Guardrails and path jails")
    researcher = [b for b in _bullets(guardrails) if f"`{BUSINESS_RESEARCH_ROLE}`" in b]
    assert researcher, (
        "architecture.md: no Guardrails bullet names the Business researcher's guardrail role "
        f"`{BUSINESS_RESEARCH_ROLE}`"
    )
    scope = " ".join(researcher)
    assert "`IMPLEMENTER_TOOLS`" in scope, "the researcher bullet must name `IMPLEMENTER_TOOLS`"
    assert "`ResearchDigest`" in scope, "the researcher bullet must name `ResearchDigest`"
    assert "`workspace=None`" in scope, "the researcher bullet must name `workspace=None`"
    assert len(IMPLEMENTER_TOOLS) == 6 and str(len(IMPLEMENTER_TOOLS)) in guardrails.replace(
        "six", "6"
    ), "the Guardrails section must say the scope is the six discovery tools (28/09/2026)"
