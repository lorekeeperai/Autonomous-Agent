"""The roles are told to copy Lorekeeper ids, never to compose them.

An id a role puts together itself - a hash tail dropped, an arity guessed, a branch guessed - is
answered `unknown_component` / `unknown_space`. The two researcher prompts say *copy every id
verbatim*; the three role prompts carry one sentence, the same in each, naming the two tools whose
results hold the ids. The sentence is general: it names no corpus.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.harness.test_pathway_rule import CORPUS_NOUNS

PROMPTS = Path(__file__).resolve().parents[2] / "autonomous_agent" / "grounding" / "prompts"
ROLE_PROMPTS = ("business.md", "architect_design.md", "developer.md")
RESEARCH_PROMPTS = ("business_research.md", "architect_research.md")

#: The one sentence, as it reads once a prompt's line wrapping is folded.
SENTENCE = (
    "Copy component and space ids from `search_code` / `list_repositories` results exactly as "
    "given; never compose one."
)
SENTENCE_CAP_WORDS = 20


def _folded(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


@pytest.mark.parametrize("name", ROLE_PROMPTS)
def test_each_role_prompt_carries_the_sentence_once(name: str) -> None:
    assert _folded(name).count(SENTENCE) == 1, name


def test_the_sentence_is_short_and_names_no_corpus() -> None:
    assert len(SENTENCE.split()) <= SENTENCE_CAP_WORDS
    assert not [noun for noun in CORPUS_NOUNS if noun.lower() in SENTENCE.lower()]


@pytest.mark.parametrize("name", RESEARCH_PROMPTS)
def test_the_researchers_keep_their_own_rule(name: str) -> None:
    assert "Copy every id verbatim from the tool output" in _folded(name)
    assert SENTENCE not in _folded(name), "said once per prompt, in the prompt's own words"
