"""The researchers copy Lorekeeper ids into their calls too, and the dump counts the composed ones.

The three role prompts carry one sentence - copy ids from the results, never compose one. The two
researcher prompts carry their own rule, which covers the digest and the next call and says *never
compose one*, in the prompt's own words and within its 30 lines (it names only the tools the
researcher holds, so the role prompts' sentence cannot be pasted in). `autonomous_agent.harness.flow_facts` counts
every `unknown_component` / `unknown_space` tool answer as `x.trace.ids_composed`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.harness.test_pathway_rule import CORPUS_NOUNS

PROMPTS = Path(__file__).resolve().parents[2] / "autonomous_agent" / "grounding" / "prompts"
RESEARCH_PROMPTS = ("business_research.md", "architect_research.md")
RULE = "never compose one (no guessed branch, arity or hash)"


def _folded(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


@pytest.mark.parametrize("name", RESEARCH_PROMPTS)
def test_each_researcher_prompt_copies_ids_into_its_calls_and_never_composes(name: str) -> None:
    text = _folded(name)
    assert "Copy every id verbatim from the tool output" in text
    assert "into your next call" in text
    assert text.count(RULE) == 1, name
    assert len((PROMPTS / name).read_text(encoding="utf-8").strip().splitlines()) <= 30


def test_the_rule_names_no_corpus() -> None:
    assert not [noun for noun in CORPUS_NOUNS if noun.lower() in RULE.lower()]


def _answer(role: str, tool: str, code: str | None, seq: int) -> dict[str, object]:
    error = (
        json.dumps({"error": {"code": code, "message": "not found: alpha-service@main::a.b#1"}})
        if code
        else "timeout"
    )
    return {
        "node": "tool",
        "phase": "result",
        "role": role,
        "seq": seq,
        "tool": tool,
        "ok": False,
        "error": error,
    }


def test_flow_facts_counts_the_composed_ids(tmp_path: Path) -> None:
    from autonomous_agent.harness import flow_facts
    from tests.harness.test_flow_facts import synthetic_run
    from tests.harness.test_flow_facts_assumed_exclusions import _append

    run = synthetic_run(tmp_path)
    before = flow_facts.collect(run)["x"]["trace"]["ids_composed"]
    assert before == {"count": 0, "by_code": {}, "by_role": {}}
    _append(
        run / "aa-runs" / "demo-task-x-1" / "trace.jsonl",
        [
            _answer("business[research-1.1]", "get_component", "unknown_component", 1),
            _answer("architect_design[segment-2]", "search_code", "unknown_space", 2),
            _answer("architect_design[segment-2]", "search_code", "unknown_space", 3),
            # Another failure, and a passing answer that only mentions the word, are not counted.
            _answer("developer[S-1]", "get_component", None, 4),
            {
                "node": "tool",
                "phase": "result",
                "role": "developer[S-1]",
                "tool": "search_docs",
                "ok": True,
                "result": "how unknown_component is answered",
            },
        ],
    )
    composed = flow_facts.collect(run)["x"]["trace"]["ids_composed"]
    assert composed == {
        "count": 3,
        "by_code": {"unknown_component": 1, "unknown_space": 2},
        "by_role": {"architect_design[segment-2]": 2, "business[research-1.1]": 1},
    }
