"""The `wait` rule and a finite loop: a `for` loop that iterates once over the output of a process
search - `for p in $(pgrep -f tool-alpha); do …; done` - captures its list before the first
iteration and ends with it, so it waits on nothing. The search in a `for` loop's word
list is not a polled search; one in a loop's condition or body is, and so is a finite
loop inside a polling loop.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import RULE_WAIT, Guardrail, wait_violation

FINITE = [
    'for p in $(pgrep -f "tool-alpha"); do echo $p $(readlink /proc/$p/cwd); done',
    # a listing, then one pass over the search's output, piped on
    (
        'ps -eo pid,etime,args | grep -i "tool-alpha" | grep -v grep; '
        'for p in $(pgrep -f "tool-alpha"); do echo $p $(readlink /proc/$p/cwd); done 2>/dev/null '
        "| sort -k2 | uniq -f1 -c"
    ),
    "for p in `pgrep -f tool-alpha`; do ls -l /proc/$p/cwd; done",
    'for p in $(pgrep -af "tool-alpha build" | cut -d" " -f1); do\n  cat /proc/$p/status | head -3\ndone',
    "cd /workspace/lib-alpha && for p in $(pgrep -f tool-alpha); do echo $p; done; echo listed",
    # two finite loops in a row, and one after a loop that ended
    "for p in $(pgrep -f tool-alpha); do echo $p; done; for q in $(pgrep -f tool-alpha); do echo $q; done",
    "for i in 1 2; do sleep 1; done; for p in $(pgrep -f tool-alpha); do echo $p; done",
]

STILL_REFUSED = [
    # the search is the loop's condition
    "while pgrep -f tool-alpha > /dev/null; do sleep 5; done; echo finished",
    # the search is in the body of a counted loop: it is run again on every pass
    'for i in $(seq 1 82); do pgrep -f "tool-alpha build" >/dev/null || break; sleep 10; done',
    "for i in 1 2 3; do if pgrep -fl tool-alpha; then sleep 20; fi; done",
    # a finite loop inside a polling loop is polled
    "while true; do for p in $(pgrep -f tool-alpha); do echo $p; done; sleep 5; done",
    "until [ -f /tmp/S-7/stop ]; do\n  for p in $(pgrep -f tool-alpha); do echo $p; done\n  sleep 5\ndone",
    # a search in the body of the finite loop itself
    "for p in $(pgrep -f tool-alpha); do while pgrep -f tool-alpha >/dev/null; do sleep 5; done; done",
    "for p in $(pgrep -f tool-alpha); do pgrep -f tool-alpha >/dev/null && sleep 5; done",
]


def _guard() -> Guardrail:
    return Guardrail(
        role="developer[S-7]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root="/workspace",
        soft=True,
        max_soft_refusals=3,
    )


@pytest.mark.parametrize("command", FINITE)
def test_a_finite_loop_over_a_process_listing_passes(command: str) -> None:
    assert wait_violation(command) is None
    assert _guard().check_call("sandbox_shell", {"command": command})


@pytest.mark.parametrize("command", STILL_REFUSED)
def test_a_polled_search_for_its_own_pattern_is_still_refused(command: str) -> None:
    why = wait_violation(command)
    assert why is not None and f"rule `{RULE_WAIT}`" in why
