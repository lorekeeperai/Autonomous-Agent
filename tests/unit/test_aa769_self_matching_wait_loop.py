"""A soft Guardrail rule: `wait` - no role may poll, in a loop, a process search by full command
line (`pgrep -f`) whose pattern the command spells itself. The loop's own shell carries the
pattern on its command line, so the search always finds a process and the loop can only end at its
bound. The refusal names what to write instead - the process id or a marker file. The same wait by
process id, a bracketed pattern that cannot match itself and a one-off search pass.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.guardrails.hooks import (
    RULE_WAIT,
    Guardrail,
    GuardrailViolation,
    wait_violation,
)
from autonomous_agent.ledger import read_trace

ROOT = "/workspace"


def _guard(role: str, ledger: dict[str, Any] | None = None) -> Guardrail:
    return Guardrail(
        role=role,
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
    )


def _event(command: str) -> SimpleNamespace:
    return SimpleNamespace(
        tool_use={"name": "sandbox_shell", "input": {"command": command}}, cancel_tool=None
    )


SELF_MATCHING = [
    'for i in $(seq 1 82); do pgrep -f "tool-alpha build" >/dev/null || break; sleep 10; done',
    "while pgrep -f tool-alpha > /dev/null; do sleep 5; done; echo finished",
    "until ! pgrep -af 'tool-alpha.*build'; do\n  sleep 5\ndone",
    "while pgrep --full 'tool-alpha build' >/dev/null 2>&1; do sleep 3; done",
    "while pgrep -u agent -f tool-alpha >/dev/null; do sleep 3; done",
    "cd /workspace/lib-alpha && for i in 1 2 3; do if pgrep -fl tool-alpha; then sleep 20; fi; done",
    # A bracketed pattern beside the text it stands for: the line that starts the command is on the
    # same command line, so the search still finds the loop's shell.
    "tool-alpha build > /tmp/b.log 2>&1 &\nwhile pgrep -f '[t]ool-alpha build'; do sleep 5; done",
]

ACCEPTED = [
    # by process id
    "while kill -0 4242 2>/dev/null; do sleep 5; done",
    "for i in $(seq 1 60); do ps -p 4242 >/dev/null || break; sleep 5; done",
    "while pgrep -P 4242 >/dev/null; do sleep 5; done",
    # a marker file
    "for i in $(seq 1 60); do test -f /tmp/S-7/build.done && break; sleep 5; done",
    # a bracketed pattern cannot match the line that spells it
    "while pgrep -f '[t]ool-alpha build' >/dev/null; do sleep 5; done",
    # a one-off search, before or after a loop
    'pgrep -f "tool-alpha build" || echo gone',
    "for i in 1 2 3; do sleep 1; done; pgrep -f tool-alpha",
    # a search by process name only: the loop's shell is not named so
    "while pgrep tool-alpha >/dev/null; do sleep 5; done",
    "while pgrep -x tool-alpha >/dev/null; do sleep 5; done",
    # words, not a command
    "echo 'while pgrep -f tool-alpha; do sleep 5; done'",
    "for f in a b; do grep -f patterns.txt $f; done",
]


@pytest.mark.parametrize("command", SELF_MATCHING)
def test_a_loop_polling_a_search_for_its_own_pattern_is_refused(command: str) -> None:
    why = wait_violation(command)
    assert why is not None
    assert f"rule `{RULE_WAIT}`" in why and "pgrep -f" in why
    # what to write instead
    assert "process id" in why and "kill -0" in why and "marker file" in why


@pytest.mark.parametrize("command", ACCEPTED)
def test_other_waits_and_one_off_searches_are_accepted(command: str) -> None:
    assert wait_violation(command) is None
    assert _guard("developer[S-7]").check_call("sandbox_shell", {"command": command})


def test_the_refusal_is_soft_counted_and_recorded(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    ledger = {"run_dir": str(run)}
    guard = _guard("developer[S-7]", ledger)
    event = _event(SELF_MATCHING[0])
    guard._before_tool_call(event)  # type: ignore[arg-type]
    assert isinstance(event.cancel_tool, str)
    assert "refusal 1 of 3" in event.cancel_tool and "marker file" in event.cancel_tool
    assert guard.soft_refusals == 1
    (record,) = read_trace(ledger)  # type: ignore[arg-type]
    assert record["rule"] == RULE_WAIT
    # The same line by process id runs.
    again = _event("while kill -0 4242 2>/dev/null; do sleep 10; done")
    guard._before_tool_call(again)  # type: ignore[arg-type]
    assert again.cancel_tool is None and guard.soft_refusals == 1


def test_the_rule_names_itself_on_the_violation() -> None:
    with pytest.raises(GuardrailViolation) as raised:
        _guard("developer[S-7]").check_call("sandbox_shell", {"command": SELF_MATCHING[1]})
    assert raised.value.rule == RULE_WAIT
