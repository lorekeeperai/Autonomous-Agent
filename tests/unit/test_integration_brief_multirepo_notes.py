"""The integration brief on a multirepo workspace says where its notes go: under `.aa/` (kept out
of every diff) or `/tmp`, never into a repository's tree or the workspace root, where a note would
land in the diff. The mono brief carries no such sentence.
"""

from __future__ import annotations

from autonomous_agent.roles.factory import integration_brief
from autonomous_agent.toolchain import MAVEN, NODE


def test_the_multirepo_brief_names_where_notes_go() -> None:
    for toolchain in (MAVEN, NODE):
        text = integration_brief(toolchain=toolchain, multirepo=True)
        assert "`.aa/`" in text and "/tmp" in text, toolchain.name
        assert "never into a repository" in text, toolchain.name


def test_the_mono_brief_is_unchanged() -> None:
    assert integration_brief() == integration_brief(multirepo=False)
    assert "never into a repository" not in integration_brief()
