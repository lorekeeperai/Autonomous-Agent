"""The Node integration pass tests touched repositories.

The Node branch of
`integration_brief` limits install and unit tests to the repositories the run changed - the start
repository and each `scratch/<repo>` with a diff - and not to every cloned repository, the clones
a story only read included; the brief
stays under its word cap. The Maven brief names neither the Node run nor a diff rule.
"""

from __future__ import annotations

from autonomous_agent.roles.factory import _developer_build_steps, integration_brief
from autonomous_agent.toolchain import NODE

#: `tests/unit/test_roles.py::test_the_integration_brief_stays_short`'s cap (strict `<`).
BRIEF_CAP_WORDS = 640
#: The scoped run the Node brief names.
SCOPED = f"Install and run `{NODE.whole_literal}` per changed repository"


def test_node_integration_brief_scopes_to_touched_repositories() -> None:
    for bound in (2, 3, 10):
        brief = integration_brief(bound, toolchain=NODE)
        assert "every cloned repository" not in brief, bound
        assert brief.count(SCOPED) == 1, bound
        assert "the start repository and each `scratch/<repo>` with a diff" in brief
        assert "inside its own directory" in brief
        # The install rule, then the scoped run, then the timeout sentence.
        assert (
            brief.index(NODE.install_sentence)
            < brief.index(SCOPED)
            < brief.index(NODE.timeout_sentence)
        )
    # The child brief describes the pass the same way.
    steps = _developer_build_steps("S-1", True, toolchain=NODE)
    assert "every cloned repository" not in steps
    assert "runs the unit tests of every changed repository once" in steps


def test_brief_within_cap() -> None:
    for bound in (2, 3, 10):
        words = len(integration_brief(bound, toolchain=NODE).split())
        assert words < BRIEF_CAP_WORDS, (bound, words)


def test_exit_criteria_node_integration_touched_repos() -> None:
    """The Node pass is told to install and test only the changed repositories, under the
    cap; the Maven brief names neither the Node run nor a diff rule."""
    for bound in (2, 3, 10):
        node = integration_brief(bound, toolchain=NODE)
        maven = integration_brief(bound)
        assert SCOPED in node and len(node.split()) < BRIEF_CAP_WORDS
        assert "per changed repository" not in maven and "with a diff" not in maven
        assert "every cloned repository" not in maven
