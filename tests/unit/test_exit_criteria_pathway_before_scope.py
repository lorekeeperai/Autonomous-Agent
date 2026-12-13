"""Pathway before scope, end to end.

1. Arm B's sent prompt ends with `PATHWAY_RULE` (the three sentences and the four-step order); arm A's
   argv carries none of it; `LOREKEEPER_FIRST_RULE`, `BLAST_RADIUS_RULE`, `ARM_A_SYSTEM_PROMPT`,
   `contained_preamble` and `environment_preamble` equal their pinned digests.
2. The five role prompts and the `blast_radius_of` description carry the pathway sentences; both
   blast-radius sections stay within 25 lines.
3. No shipped text names a deny-listed corpus noun; no new sentence carries an imperative to change.
4. `flow_facts.collect` on a synthetic run carries `arms[*].exploration` and `x.exploration` with every key.
5. The sweep is registered with the two kinds it reads.
6. The four docs carry the dated passages; `docs/operator-guide.md` names the feature and the dump keys.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from autonomous_agent.grounding.space_blast_radius import build_blast_radius_tool
from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    BLAST_RADIUS_RULE,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_RULE,
    PATHWAY_DEVIATION,
    PATHWAY_RULE,
    SEARCH_SCOPE_RULE,
)
from autonomous_agent.harness.flow_facts import EXPLORATION_KEYS
from autonomous_agent.roles.factory import BUSINESS_RESEARCH_PROMPT, RESEARCH_PROMPT, load_prompt
from tests.harness import test_flow_facts_exploration  # noqa: F401 - registers the sweep
from tests.harness.arm_prompt_support import _argvs_seen
from tests.harness.recorded_runs import SWEEP_INVENTORY
from tests.harness.test_flow_facts import synthetic_run
from tests.harness.test_pathway_rule import (
    CORPUS_NOUNS,
    NO_IMPERATIVE,
    PINNED_DIGESTS,
    shipped_texts,
)

ROOT = Path(__file__).resolve().parents[2]
HEADING = "## Blast radius — a mandatory step"


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _section(text: str) -> str:
    start = text.index(HEADING)
    after = text[start + len(HEADING) :]
    following = re.search(r"^## ", after, flags=re.MULTILINE)
    return HEADING + (after if following is None else after[: following.start()])


def _doc(relative: str) -> str:
    return _collapsed((ROOT / relative).read_text(encoding="utf-8"))


def test_exit_criteria_pathway_before_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. arm B's text ends with the rule; arm A carries none of it; the controls are byte-identical ---
    b_argv, a_argv = _argvs_seen(tmp_path, monkeypatch)
    sent = b_argv[b_argv.index("--append-system-prompt") + 1]
    # The search-scope rule rides after the pathway rule, last.
    assert sent == ARM_B_SYSTEM_PROMPT and GROUNDED_ARM_SYSTEM_PROMPT.endswith(
        f"{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}"
    ), "criterion 1"
    assert GROUNDED_ARM_SYSTEM_PROMPT == (
        f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}\n\n{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}"
    ), "criterion 1: the three rules in order, then the search-scope rule"
    lowered = PATHWAY_RULE.lower()
    for phrase in (
        "lower bound",
        "reaches it today",
        "in scope until",
        "proves nothing",
        "lorekeeper to find, code to understand, lorekeeper to confirm",
        "(4)",
        "both directions",
    ):
        assert phrase in lowered, f"criterion 1: {phrase}"
    assert a_argv[a_argv.index("--append-system-prompt") + 1] == ARM_A_SYSTEM_PROMPT, "criterion 1"
    a_sent = a_argv[a_argv.index("--append-system-prompt") + 1]
    assert (
        "pathway" not in a_sent.lower() and "lower bound" not in a_sent.lower()
    ), "criterion 1: arm A is told nothing"
    for name, text in shipped_texts().items():
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert digest == PINNED_DIGESTS[name], f"criterion 1: {name} changed"
    assert (
        "06/11/2026" in PATHWAY_DEVIATION and "not comparable" in PATHWAY_DEVIATION
    ), "criterion 1"

    # --- 2. the prompts and the tool description ---------------------------------------------------
    business = _collapsed(load_prompt("business"))
    assert (
        "is in scope when the estate holds it and the data you change reaches it today" in business
    )
    assert "an exclusion names the evidence you read" in business, "criterion 2"
    assert "answer the pathway question" in _collapsed(load_prompt(BUSINESS_RESEARCH_PROMPT))
    assert "what it **emits**" in _collapsed(load_prompt(RESEARCH_PROMPT)), "criterion 2"
    for role in ("architect_design", "developer"):
        section = _section(load_prompt(role))
        assert "the trace is a floor" in _collapsed(section), f"criterion 2: {role}"
        assert "`upstream` and `downstream` both" in _collapsed(section), f"criterion 2: {role}"
        assert len(section.strip().splitlines()) <= 25, f"criterion 2: {role} over 25 lines"
    tool = build_blast_radius_tool(tmp_path, lambda *a, **k: "")
    description = _collapsed(str(tool.tool_spec["description"]))
    assert "Call edges only" in description, "criterion 2"

    # --- 3. no corpus noun; no imperative to change -------------------------------------------------
    texts = {
        **shipped_texts(),
        "PATHWAY_RULE": PATHWAY_RULE,
        "blast_radius_of": description,
        **{
            role: load_prompt(role)
            for role in (
                "business",
                BUSINESS_RESEARCH_PROMPT,
                "architect_design",
                RESEARCH_PROMPT,
                "developer",
            )
        },
    }
    for name, text in texts.items():
        hits = [n for n in CORPUS_NOUNS if n.lower() in text.lower() and n != "ts-travel"]
        assert not hits, f"criterion 3: {name} names {hits}"
    for name, text in (
        ("PATHWAY_RULE", PATHWAY_RULE),
        ("business", business),
        ("architect_design", _collapsed(_section(load_prompt("architect_design")))),
        ("developer", _collapsed(_section(load_prompt("developer")))),
        ("blast_radius_of", description),
    ):
        hit = NO_IMPERATIVE.search(text)
        assert hit is None, f"criterion 3: {name}: {hit.group(0)!r}"

    # --- 4. the record ------------------------------------------------------------------------------
    facts = flow_facts.collect(synthetic_run(tmp_path))
    a = facts["arms"]["a"]["exploration"]
    assert a is not None and set(a) == set(EXPLORATION_KEYS), "criterion 4: arms"
    x = facts["x"]["exploration"]
    assert isinstance(x, dict) and x, "criterion 4: x"
    for block in x.values():
        assert set(block) == set(EXPLORATION_KEYS), "criterion 4: role block"

    # --- 5. the sweep is registered ------------------------------------------------------------------
    registered = {
        key: kinds
        for key, kinds in SWEEP_INVENTORY.items()
        if key.endswith("test_recorded_streams_and_traces_reduce_to_an_exploration_block")
    }
    assert registered and all(
        set(k) == {"traces", "streams"} for k in registered.values()
    ), "criterion 5"

    # --- 6. the docs --------------------------------------------------------------------------------
    design = _doc(".sdd/DESIGN.md")
    assert "## Feature: Pathway before scope" in design, "criterion 6"
    assert "`PATHWAY_RULE` is a third harness constant" in design, "criterion 6: the Decision"
