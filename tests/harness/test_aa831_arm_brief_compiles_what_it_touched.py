"""The agent arms' cost brief tells the agent that compiling and testing what it changed is enough
between whole-tree builds.

A whole-tree compile-only build takes minutes on the hosted backend's single multi-module tree,
and a session that has compiled and tested its changed modules in scoped runs learns nothing more
from it. The sentence is the third of the brief every agent arm's prompt ends with; it names no
build tool.
"""

from __future__ import annotations

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import multirepo as multirepo_mod

ROW = "AA-831"


def test_the_sentence_scopes_builds_to_what_changed_and_keeps_one_whole_tree_build() -> None:
    sentence = dict(multirepo_mod.ARM_COST_BRIEF)[ROW]
    lowered = sentence.lower()
    for phrase in (
        "compile and test only the modules you changed",
        "those that use what you changed",
        "whole tree",
        "at most once",
    ):
        assert phrase in lowered, phrase
    # One sentence, short, and no build tool named: it goes to every agent arm on every estate.
    assert sentence.count(". ") == 0 and sentence.endswith(".")
    assert len(sentence) <= 170
    for tool in ("mvn", "maven", "npm", "gradle", "tsc", "make "):
        assert tool not in lowered, tool


def test_the_brief_opens_with_the_three_sentences_in_row_order_and_stays_short() -> None:
    """A fourth sentence follows these three: the brief opens with them, and its whole size is
    pinned by that sentence's test."""
    rows = [row for row, _ in multirepo_mod.ARM_COST_BRIEF]
    assert rows[:3] == ["AA-796", "AA-797", ROW]
    brief = multirepo_mod.arm_cost_brief()
    sentences = [sentence for _, sentence in multirepo_mod.ARM_COST_BRIEF[:3]]
    opening = " ".join([multirepo_mod.ARM_COST_BRIEF_HEADING, *sentences])
    assert brief.startswith(opening)
    # The stated size of these three sentences: what every agent arm re-reads on every turn.
    assert len(opening) == 452
    assert sentences[-1] in multirepo_mod.arms_text("")
    assert sentences[-1] in multirepo_mod.arms_text(multirepo_mod.mono_preamble(["svc-alpha"]))


def test_the_deviation_names_the_row() -> None:
    deviation = abx_harness.ARM_COST_BRIEF_DEVIATION
    assert ROW in deviation and "whole tree at most once" in deviation
