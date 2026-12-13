"""The agent arms' cost brief tells the agent to let a whole-tree build continue past a module that
fails.

A whole-tree build without the option that continues past a failing module stops at the first
module that fails and is followed by another whole-tree build. The sentence is the fourth of the
brief every agent arm's prompt ends with; it names no build tool.
"""

from __future__ import annotations

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import multirepo as multirepo_mod

ROW = "AA-841"


def test_the_sentence_asks_a_whole_tree_build_to_continue_past_a_failing_module() -> None:
    sentence = dict(multirepo_mod.ARM_COST_BRIEF)[ROW]
    lowered = sentence.lower()
    for phrase in ("whole-tree build", "continue past a module that fails", "every failure"):
        assert phrase in lowered, phrase
    # One sentence, short, and neither a build tool nor one tool's option named: it goes to every
    # agent arm on every estate.
    assert sentence.count(". ") == 0 and sentence.endswith(".")
    assert len(sentence) <= 100
    for tool in ("mvn", "maven", "npm", "gradle", "tsc", "make ", "-fae", "fail-at-end", "--"):
        assert tool not in lowered, tool


def test_the_brief_is_the_four_sentences_in_row_order_and_stays_short() -> None:
    rows = [row for row, _ in multirepo_mod.ARM_COST_BRIEF]
    assert rows == ["AA-796", "AA-797", "AA-831", ROW]
    brief = multirepo_mod.arm_cost_brief()
    sentences = [sentence for _, sentence in multirepo_mod.ARM_COST_BRIEF]
    assert brief == " ".join([multirepo_mod.ARM_COST_BRIEF_HEADING, *sentences])
    # The stated size of the brief: what every agent arm re-reads on every turn.
    assert len(brief) == 549
    assert len(brief) <= 560
    assert multirepo_mod.arms_text("").endswith(sentences[-1] + "\n")
    assert multirepo_mod.arms_text(multirepo_mod.mono_preamble(["svc-alpha"])).endswith(
        sentences[-1] + "\n"
    )


def test_the_deviation_names_the_row() -> None:
    deviation = abx_harness.ARM_COST_BRIEF_DEVIATION
    assert ROW in deviation and "continue past a module that fails" in deviation
