"""Node test runs die at their own timeout.

In `cd scratch/<repo> && timeout 60 npx tape … | head -20`, `timeout` stops `npx`, a node child
that ignores TERM keeps the pipe to
`head` open, and only the sandbox's own `timeout -k 5 600` ends the call. So
the Node toolchain's `timeout_sentence` tells a child (and the integration pass) to give a
test or install command its own `timeout -s KILL <N>` - GNU `timeout` signals its child's whole process
group, so with KILL the group dies at the deadline - to send the output to a log under `/tmp/` and read
it, and never to pipe it into `head`/`tail`. The first two tests pin the mechanism with a real `timeout`
over a shell whose grandchild ignores TERM; the others pin the text. The Maven brief carries no
such sentence.
"""

from __future__ import annotations

import shutil
import subprocess
import time

import pytest

from autonomous_agent import processes
from autonomous_agent.roles.factory import _developer_build_steps, integration_brief
from autonomous_agent.toolchain import MAVEN, NODE

#: The grandchild outlives a plain `timeout` by this long; it bounds the plain-timeout test.
HOLD_S = 6
#: `timeout`'s own deadline in both pipelines.
DEADLINE_S = 1

needs_timeout = pytest.mark.skipif(shutil.which("timeout") is None, reason="no `timeout` on PATH")


def _pipeline(timeout_args: str) -> float:
    """Seconds a `timeout <args> … | head -1` pipeline takes when the timed command's own child exits on
    TERM but its grandchild ignores TERM and holds stdout - the npx / node shape."""
    inner = f'trap \\"\\" TERM; sleep {HOLD_S}'
    command = f"timeout {timeout_args} sh -c 'sh -c \"{inner}\"; :' | head -1"
    started = time.monotonic()
    processes.run(
        ["sh", "-c", command],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=HOLD_S + 10,
        check=False,
    )
    return time.monotonic() - started


@needs_timeout
def test_plain_timeout_leaves_a_term_ignoring_child_holding_the_pipe() -> None:
    elapsed = _pipeline(str(DEADLINE_S))
    assert (
        elapsed > DEADLINE_S + 2
    ), f"{elapsed:.1f} s: the TERM-ignoring child should hold the pipe"


@needs_timeout
def test_timeout_with_kill_ends_the_group_at_the_deadline() -> None:
    elapsed = _pipeline(f"-s KILL {DEADLINE_S}")
    assert elapsed < DEADLINE_S + 2, f"{elapsed:.1f} s: KILL should reach the whole process group"


def test_node_brief_names_timeout_kill_and_no_pipe() -> None:
    sentence = NODE.timeout_sentence
    for needle in (
        "`timeout -s KILL <N>`",
        "process group",
        "/tmp/",
        "`head`",
        "`tail`",
        "never pipe",
    ):
        assert needle in sentence, needle
    assert MAVEN.timeout_sentence == ""
    for story in ("S-1", None):
        steps = _developer_build_steps(story, True, toolchain=NODE)
        assert steps.count(sentence) == 1, story
        # After the log redirect it refines, before step (3).
        assert steps.index("test.log 2>&1") < steps.index(sentence) < steps.index("(3) **Read")
    # The no-shell sentence promises no build and names no timeout.
    assert "timeout" not in _developer_build_steps("S-1", False, toolchain=NODE)


def test_exit_criteria_node_timeout_kill() -> None:
    """Both Node briefs a child or the
    integration pass reads carry the sentence once, under the cap; no Maven brief carries it."""
    sentence = NODE.timeout_sentence
    for bound in (2, 3, 10):
        node = integration_brief(bound, toolchain=NODE)
        assert node.count(sentence) == 1, bound
        assert (
            node.index(NODE.install_sentence) < node.index(sentence) < node.index("Write anything")
        )
        assert len(node.split()) < 640, (bound, len(node.split()))
        assert "timeout -s KILL" not in integration_brief(bound)
    assert "timeout -s KILL" not in _developer_build_steps("S-1", True)
    assert "timeout -s KILL" in _developer_build_steps("S-1", True, toolchain=NODE)
