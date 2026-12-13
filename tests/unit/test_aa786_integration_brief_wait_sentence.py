"""The integration pass's brief says how to wait for a background command.

Every Developer with a shell has `BACKGROUND_WAIT_BULLET` in its run section - wait on the
process id or a marker file, never in a loop on a process-name search, which finds the loop's own
shell and runs to its bound. The integration pass reads `integration_brief`, not that section, so
the brief carries the sentence itself.
"""

from __future__ import annotations

import pytest

from autonomous_agent.roles.factory import (
    BACKGROUND_WAIT_BULLET,
    BACKGROUND_WAIT_SENTENCE,
    integration_brief,
)
from autonomous_agent.toolchain import MAVEN, NODE, Toolchain


def test_the_sentence_is_the_bullets_own_words() -> None:
    assert BACKGROUND_WAIT_BULLET == f"- {BACKGROUND_WAIT_SENTENCE}\n"
    for said in ("process id", "`$!`", "kill -0", "marker file", "`pgrep -f <pattern>`"):
        assert said in BACKGROUND_WAIT_SENTENCE, said


@pytest.mark.parametrize("toolchain", [MAVEN, NODE], ids=["maven", "node"])
@pytest.mark.parametrize("multirepo", [False, True], ids=["mono", "multirepo"])
def test_the_integration_brief_holds_the_wait_sentence_on_both_layouts(
    toolchain: Toolchain, multirepo: bool
) -> None:
    brief = integration_brief(3, toolchain=toolchain, multirepo=multirepo)
    assert brief.count(BACKGROUND_WAIT_SENTENCE) == 1
    # After the sentence that keeps a build in the foreground, before the conventions check.
    assert (
        brief.index("never backgrounded")
        < brief.index(BACKGROUND_WAIT_SENTENCE)
        < brief.index("Check `design/conventions.md`")
    )
    assert "\n- " not in brief  # prose, not a bullet
    assert len(brief.split()) < 640
