"""The agent arms' environment text tells the agent to issue independent reads, searches and
lookups together in one turn.

A turn that holds one read, search or lookup naming nothing the turn before it returned could have
been issued with that turn, and re-reads the whole context once more. The sentence is the second of
the cost brief every agent arm's prompt ends with.
"""

from __future__ import annotations

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import multirepo as multirepo_mod

ROW = "AA-797"


def test_the_sentence_asks_for_independent_calls_in_one_turn() -> None:
    sentence = dict(multirepo_mod.ARM_COST_BRIEF)[ROW]
    lowered = sentence.lower()
    for phrase in ("reads", "searches", "lookups", "do not depend", "together in one turn"):
        assert phrase in lowered, phrase
    assert sentence.count(". ") == 0 and sentence.endswith(".")
    assert len(sentence) <= 170


def test_the_brief_opens_with_the_two_sentences_in_row_order_and_stays_short() -> None:
    """A third sentence follows these two: the brief opens with them, and its whole size is pinned
    by that sentence's test."""
    rows = [row for row, _ in multirepo_mod.ARM_COST_BRIEF]
    assert rows[:2] == ["AA-796", ROW]
    brief = multirepo_mod.arm_cost_brief()
    first, second = (sentence for _, sentence in multirepo_mod.ARM_COST_BRIEF[:2])
    opening = f"{multirepo_mod.ARM_COST_BRIEF_HEADING} {first} {second}"
    assert brief.startswith(opening)
    # The stated size of these two sentences: what every agent arm re-reads on every turn.
    assert len(opening) <= 360
    assert second in multirepo_mod.arms_text("")
    assert second in multirepo_mod.arms_text(multirepo_mod.mono_preamble(["svc-alpha"]))


def test_the_deviation_names_the_row() -> None:
    deviation = abx_harness.ARM_COST_BRIEF_DEVIATION
    assert ROW in deviation and "together in one turn" in deviation
