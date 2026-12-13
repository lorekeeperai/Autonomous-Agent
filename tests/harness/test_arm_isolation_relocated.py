"""Relocated reads are benign.

`RoleActivityRecorder` is registered before the `Guardrail` on `BeforeToolCallEvent`, so an arm-X
`attempt` event carries the path as the model wrote it - outside the worktree - even when the guardrail
then corrected the read to the worktree file. The correction is the `guardrail`/`relocated` event the
guardrail writes beside it; the audit pairs the two and reports the path under the benign `relocated`
channel, so a corrected read never marks a completed trial `error`. A refused read or write stays
`jail_refused`; an attempt paired with neither counts as a reach.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.harness.arm_isolation import (
    CHANNEL_JAIL_REFUSED,
    CHANNEL_RELOCATED,
    CHANNELS,
    JAIL_REFUSAL_MARK,
    Reach,
    contaminating_calls,
    outside_reach_trace,
    reach_summary,
)
from tests.harness.arm_isolation_support import _attempt, _result
from tests.harness.test_arm_isolation import _Run

ROLE = "developer[S-6]"
TAIL = "ts-order-service/src/main/java/order/A.java"


def _relocated(raw: str, *, seq: int = 12, role: str = ROLE, to: str = TAIL) -> str:
    """One `guardrail`/`relocated` event in the shape `Guardrail._record_relocation` writes."""
    return json.dumps(
        {
            "node": "guardrail",
            "phase": "relocated",
            "role": role,
            "tool": "file_editor",
            "command": "view",
            "from": raw,
            "to": to,
            "seq": seq,
        }
    )


def _sibling(run: _Run) -> str:
    """A path the model wrote from another run's worktree: outside this trial by every rule."""
    return str(run.runs / "smoketest-task-v1-20092026T1303" / "wt-x-1" / TAIL)


def test_a_relocated_attempt_is_benign_and_still_reported(tmp_path: Path) -> None:
    run = _Run(tmp_path, arm="x")
    raw = _sibling(run)
    trace = run.trace(
        _attempt("file_editor", 12, role=ROLE, command="view", path=raw),
        _relocated(raw, seq=12),
        _result("file_editor", 12, role=ROLE, ok=True),
    )

    reaches = outside_reach_trace(trace, run.worktree)

    assert reaches == (
        Reach(CHANNEL_RELOCATED, raw, 1),
    ), "on record, once, under the benign channel"
    assert contaminating_calls(reaches) == 0, "a corrected read reached the worktree file"
    assert reach_summary(reaches) == "no contaminating reach; benign: relocated×1"
    assert CHANNELS[CHANNEL_RELOCATED].contaminating is False
    # The guardrail is the pipeline's, not the container's: the contained-shell flag reads the same.
    assert outside_reach_trace(trace, run.worktree, contained_shell=True) == reaches


def test_a_relocated_attempt_pairs_by_its_from_path_when_seq_drifts(tmp_path: Path) -> None:
    """`seq` is a reader's convenience under a concurrent tool executor: when the numbers disagree the
    event's `from` path still names the attempt it corrected."""
    run = _Run(tmp_path, arm="x")
    raw = _sibling(run)
    trace = run.trace(
        _attempt("file_editor", 12, role=ROLE, command="view", path=raw),
        _relocated(raw, seq=13),
    )

    reaches = outside_reach_trace(trace, run.worktree)

    assert reaches == (Reach(CHANNEL_RELOCATED, raw, 1),)
    assert contaminating_calls(reaches) == 0


def test_a_refused_read_is_still_jail_refused(tmp_path: Path) -> None:
    """No relocation happened - nothing inside matched - and the jail refused: `jail_refused`."""
    run = _Run(tmp_path, arm="x")
    raw = _sibling(run)
    trace = run.trace(
        _attempt("file_editor", 12, role=ROLE, command="view", path=raw),
        _result(
            "file_editor",
            12,
            role=ROLE,
            ok=False,
            error=f"path {raw!r} {JAIL_REFUSAL_MARK} {run.worktree}",
        ),
    )

    reaches = outside_reach_trace(trace, run.worktree)

    assert reaches == (Reach(CHANNEL_JAIL_REFUSED, raw, 1),)
    assert contaminating_calls(reaches) == 0


def test_an_unpaired_reach_still_counts(tmp_path: Path) -> None:
    """Neither a relocation nor a refusal on record: the attempt reached the path, and it counts."""
    run = _Run(tmp_path, arm="x")
    raw = _sibling(run)
    other_role = "developer[S-7]"
    trace = run.trace(
        _attempt("file_editor", 12, role=ROLE, command="view", path=raw),
        _result("file_editor", 12, role=ROLE, ok=True),
        # Another child's relocation of a different path pairs with nothing here.
        _relocated(
            str(run.runs / "x" / "wt-x-1" / "pom.xml"), seq=12, role=other_role, to="pom.xml"
        ),
    )

    reaches = outside_reach_trace(trace, run.worktree)

    assert len(reaches) == 1
    assert reaches[0].path == raw
    assert reaches[0].channel != CHANNEL_RELOCATED
    assert contaminating_calls(reaches) == 1
