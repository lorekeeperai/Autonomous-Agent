"""The grounded agents scope `search_code` to their own estate, and the record shows whether they
did.

One store may hold more than the estate a task lives in, and a `search_code` call without `space_ids`
reads all of it. `list_repositories` returns `space_id`, `space_kind`, `repo_url`, `last_commit_sha`,
`last_ingested_at` and `component_count` per space - nothing that says which estate a space belongs
to - so the rule keys on what an agent is already told: the repositories its working environment
lists (the estate listing of the preambles). A fourth constant, `SEARCH_SCOPE_RULE`, rides last in
arm B's Lorekeeper rules; every arm-X role prompt carries one sentence; arm A - no Lorekeeper - is told
nothing. The `exploration` block counts `search_code` calls, scoped and unscoped, from a stream and
from a trace.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, flow_facts
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    BLAST_RADIUS_RULE,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_RULE,
    PATHWAY_RULE,
    arm_system_prompt,
)
from tests.harness.test_pathway_rule import CORPUS_NOUNS

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "autonomous_agent" / "grounding" / "prompts"
ROLE_PROMPTS = ("business.md", "architect_design.md", "developer.md")
RESEARCH_PROMPTS = ("business_research.md", "architect_research.md")

#: The one sentence of the three role prompts, as it reads once the line wrapping is folded.
ROLE_SENTENCE = (
    "On every `search_code` call pass `space_ids`: the `list_repositories` ids, copied, of the "
    "repositories this run works in (the ones your input lists or names); search without them only "
    "after a scoped search found nothing, and say why."
)
#: The researchers' clause, in their prompts' own words and inside their 30 lines.
RESEARCH_CLAUSE = (
    "Every `search_code` call carries `space_ids` - the spaces the question names or reaches; "
    "unscoped only after a scoped search found nothing, said in `notes`."
)


def _folded(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


# --- the rule -------------------------------------------------------------------------------------


def test_the_rule_says_scope_every_search_with_listed_ids() -> None:
    rule = abx_harness.SEARCH_SCOPE_RULE
    lowered = rule.lower()
    for needle in ("`search_code`", "`space_ids`", "`list_repositories`"):
        assert needle in rule, needle
    assert "every `search_code` call" in lowered
    # Which spaces: the ones of the repositories the working environment lists - the disclosed channel.
    assert "working environment lists" in lowered and "before `@`" in rule
    # Ids are copied, never composed; an unknown id fails the call.
    assert (
        "verbatim" in lowered and "never compose" in lowered and "fails the whole call" in lowered
    )
    # Widening is allowed only after an empty scoped search, with the reason said.
    assert "only after a scoped search found nothing" in lowered and "say why" in lowered
    assert 60 <= len(rule.split()) <= 150, len(rule.split())


def test_the_rule_names_no_corpus_and_bakes_no_id() -> None:
    texts = {
        "SEARCH_SCOPE_RULE": abx_harness.SEARCH_SCOPE_RULE,
        "SEARCH_SCOPE_DEVIATION": abx_harness.SEARCH_SCOPE_DEVIATION,
        "ROLE_SENTENCE": ROLE_SENTENCE,
        "RESEARCH_CLAUSE": RESEARCH_CLAUSE,
    }
    for name, text in texts.items():
        hits = [noun for noun in CORPUS_NOUNS if noun.lower() in text.lower()]
        assert not hits, f"{name} names a corpus noun: {hits}"
        # No space id is written into the text: an id is `<repository>@<branch>`.
        assert "@main" not in text and "@master" not in text, name


def test_arm_b_carries_the_rule_last_among_its_lorekeeper_rules_and_arm_a_none_of_it() -> None:
    rule = abx_harness.SEARCH_SCOPE_RULE
    assert (
        GROUNDED_ARM_SYSTEM_PROMPT
        == f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}\n\n{PATHWAY_RULE}\n\n{rule}"
    )
    for toolchain in ("maven", "node"):
        sent_b = arm_system_prompt("b", toolchain)
        sent_a = arm_system_prompt("a", toolchain)
        assert sent_b == f"{GROUNDED_ARM_SYSTEM_PROMPT}\n\n{sent_a}"
        assert rule in sent_b and sent_b.index(PATHWAY_RULE) < sent_b.index(rule)
        assert rule not in sent_a and "space_ids" not in sent_a
    assert rule in ARM_B_SYSTEM_PROMPT and "space_ids" not in ARM_A_SYSTEM_PROMPT
    # Arm X's preamble stays the Lorekeeper-first rule alone: its roles carry their own sentence.
    assert "space_ids" not in LOREKEEPER_FIRST_RULE


# --- arm X's roles --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ROLE_PROMPTS)
def test_each_role_prompt_carries_the_sentence_once(name: str) -> None:
    assert _folded(name).count(ROLE_SENTENCE) == 1, name


@pytest.mark.parametrize("name", RESEARCH_PROMPTS)
def test_each_researcher_prompt_carries_the_clause_within_its_cap(name: str) -> None:
    assert _folded(name).count(RESEARCH_CLAUSE) == 1, name
    assert len((PROMPTS / name).read_text(encoding="utf-8").strip().splitlines()) <= 30


def test_the_sentences_are_short() -> None:
    assert len(ROLE_SENTENCE.split()) <= 45
    assert len(RESEARCH_CLAUSE.split()) <= 30


# --- the measurement ------------------------------------------------------------------------------

_CALLS: list[tuple[str, dict[str, Any] | None]] = [
    ("mcp__lorekeeper__list_repositories", {}),
    ("mcp__lorekeeper__search_code", {"query": "alpha", "space_ids": ["a@m", "b@m"]}),
    ("mcp__lorekeeper__search_code", {"query": "beta"}),
    ("mcp__lorekeeper__search_code", {"query": "gamma", "space_ids": []}),
    ("mcp__lorekeeper__search_code", {"query": "delta", "space_ids": None}),
    ("mcp__lorekeeper__search_code", None),
    ("search_code", {"query": "epsilon", "space_ids": ["c@m"]}),
    # Not `search_code`: a scoped call of another tool is not counted here.
    ("mcp__lorekeeper__search_docs", {"query": "zeta", "space_ids": ["a@m"]}),
    ("Bash", {"command": "ls"}),
]


def test_the_block_counts_scoped_and_unscoped_search_code_calls() -> None:
    block = flow_facts.exploration_from_calls(_CALLS, [])
    assert set(block) == set(flow_facts.EXPLORATION_KEYS)
    assert block["search_code_calls"] == 6
    assert block["search_code_scoped"] == 2
    assert block["search_code_unscoped"] == 4
    assert block["search_code_scope"] == "scoped 2 of 6"
    assert block["lorekeeper_calls_by_tool"]["search_code"] == 6


def test_a_block_without_search_code_reads_zero_of_zero() -> None:
    block = flow_facts.exploration_from_calls([("list_repositories", {})], [])
    assert (block["search_code_calls"], block["search_code_scoped"]) == (0, 0)
    assert block["search_code_unscoped"] == 0 and block["search_code_scope"] == "scoped 0 of 0"


def _stream(path: Path) -> Path:
    records = [
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "id": f"t{i}", "name": name, "input": args or {}}
                    for i, (name, args) in enumerate(_CALLS)
                ]
            },
        }
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_a_stream_yields_the_counts(tmp_path: Path) -> None:
    block = flow_facts.exploration_from_stream(_stream(tmp_path / "stream-b-1.jsonl"))
    assert block is not None
    assert block["search_code_scope"] == "scoped 2 of 6"


def _trace(path: Path) -> Path:
    events = [
        {"node": "tool", "phase": "attempt", "role": "business", "tool": "search_code", "args": a}
        for a in ({"query": "alpha", "space_ids": ["a@m"]}, {"query": "beta"})
    ] + [
        {
            "node": "tool",
            "phase": "attempt",
            "role": "architect",
            "tool": "search_code",
            "args": {"query": "gamma", "space_ids": ["a@m", "b@m"]},
        },
        {"node": "tool", "phase": "result", "role": "architect", "tool": "search_code"},
    ]
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


def test_a_trace_yields_the_counts_per_role_and_over_the_whole_arm(tmp_path: Path) -> None:
    trace = _trace(tmp_path / "trace.jsonl")
    by_role = flow_facts.exploration_from_trace(trace)
    assert by_role is not None
    assert by_role["business"]["search_code_scope"] == "scoped 1 of 2"
    assert by_role["architect"]["search_code_scope"] == "scoped 1 of 1"
    whole = flow_facts.exploration_of_whole_trace(trace)
    assert whole is not None
    assert (whole["search_code_calls"], whole["search_code_scoped"]) == (3, 2)
    assert whole["search_code_unscoped"] == 1 and whole["search_code_scope"] == "scoped 2 of 3"


# --- the record -----------------------------------------------------------------------------------


def _main_body(module: Any) -> str:
    tree = ast.parse(inspect.getsource(module))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    return ast.unparse(main)


def test_the_deviation_is_dated_and_recorded_by_every_entry_point() -> None:
    deviation = abx_harness.SEARCH_SCOPE_DEVIATION
    lowered = deviation.lower()
    for phrase in ("10/11/2026", "arm b", "arm a", "search_scope_rule", "not comparable"):
        assert phrase in lowered, phrase
    harness = _main_body(abx_harness)
    assert harness.index("PATHWAY_DEVIATION") < harness.index("SEARCH_SCOPE_DEVIATION")
    assert harness.index("SEARCH_SCOPE_DEVIATION") < harness.index("write_run_meta(")
    source = inspect.getsource(abx_benchmark)
    functions = [
        ast.unparse(n)
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and "BLAST_RADIUS_DEVIATION" in ast.unparse(n)
    ]
    assert functions, "abx_benchmark records BLAST_RADIUS_DEVIATION in no function"
    body = functions[0]
    assert body.index("PATHWAY_DEVIATION") < body.index("SEARCH_SCOPE_DEVIATION")
