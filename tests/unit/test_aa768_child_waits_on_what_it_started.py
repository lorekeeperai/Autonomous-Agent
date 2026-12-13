"""The Developer child's input says how to wait for a background command.

A loop around a process search by command line never ends by itself: the loop's own shell carries
the pattern on its command line, so the search always finds something. One bullet in the run
section of a Developer with a shell names what to wait on - the process id or a marker file - on
every layout and toolchain; a Developer without a shell and the plan-only section do not carry it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.roles.factory import BACKGROUND_WAIT_BULLET, _developer_run_section
from autonomous_agent.toolchain import MAVEN, NODE

ESTATE = "/estate/bare"


@pytest.mark.parametrize("toolchain", [MAVEN, NODE], ids=lambda t: t.name)
@pytest.mark.parametrize("estate_source", [None, ESTATE], ids=["mono", "multirepo"])
def test_a_child_with_a_shell_is_told_what_to_wait_on(toolchain, estate_source) -> None:  # type: ignore[no-untyped-def]
    text = _developer_run_section(
        Path("/workspace"),
        True,
        shell=True,  # nosec B604 - keyword of a prompt builder, no process is started
        story="S-7",
        toolchain=toolchain,
        estate_source=estate_source,
    )
    assert text.count(BACKGROUND_WAIT_BULLET) == 1
    for said in ("process id", "`$!`", "kill -0 <pid>", "marker file", "`pgrep -f"):
        assert said in BACKGROUND_WAIT_BULLET, said
    assert BACKGROUND_WAIT_BULLET.startswith("- ") and BACKGROUND_WAIT_BULLET.endswith("\n")


def test_the_bullet_stays_short() -> None:
    assert len(BACKGROUND_WAIT_BULLET.split()) <= 75


def test_no_shell_and_plan_only_do_not_carry_it() -> None:
    no_shell = _developer_run_section(Path("/workspace"), True, shell=False, story="S-7")
    plan_only = _developer_run_section(None, False)
    for text in (no_shell, plan_only):
        assert "pgrep" not in text and "marker file" not in text
