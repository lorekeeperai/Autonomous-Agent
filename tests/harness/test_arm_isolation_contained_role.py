"""The audit's `contained_role` channel: a
pipeline tool attempt whose trace event carries `container` named paths inside a role container, so
they are benign - `/workspace` is the trial worktree mounted, `/shared` the run's shared pages - and an
attempt without the key is classified by the other rules.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.harness.arm_isolation import (
    CHANNEL_CONTAINED_ROLE,
    CHANNEL_ENCLOSING,
    CHANNEL_JAIL_REFUSED,
    CHANNEL_RELOCATED,
    CHANNELS,
    Attempt,
    _identity,
    _tally_attempts,
    _trace_calls,
    contaminating_calls,
    outside_reach_trace,
)


def _event(seq: int, path: str, *, container: str | None = None) -> str:
    event = {
        "node": "tool",
        "phase": "attempt",
        "role": "developer[S-1]",
        "seq": seq,
        "tool": "file_editor",
        "args": {"command": "view", "path": path},
    }
    if container:
        event["container"] = container
    return json.dumps(event)


def test_a_contained_attempts_container_paths_are_benign(tmp_path: Path) -> None:
    run_dir = tmp_path / "harness-run"
    aa_run = run_dir / "aa-runs" / "cli-abc"
    aa_run.mkdir(parents=True)
    worktree = run_dir / "wt-x-1"
    worktree.mkdir()
    trace = aa_run / "trace.jsonl"
    outside = str(run_dir / "aa-runs")
    trace.write_text(
        "\n".join(
            [
                _event(1, "/workspace/src/A.java", container="aa-cli-abc-child-S-1-1"),
                _event(2, "/shared/stories/S-1.md", container="aa-cli-abc-child-S-1-1"),
                _event(3, outside, container="aa-cli-abc-child-S-1-1"),
                _event(4, outside),
            ]
        )
        + "\n"
    )
    attempts = _trace_calls(trace.read_text().splitlines())
    assert [a.contained_role for a in attempts] == [True, True, True, False]
    reaches = outside_reach_trace(trace, worktree)
    contained = [r for r in reaches if r.channel == CHANNEL_CONTAINED_ROLE]
    assert [(r.path, r.count) for r in contained] == [(outside, 1)]
    # The same path from the uncontained attempt keeps whatever contaminating channel it had.
    others = [r for r in reaches if r.channel != CHANNEL_CONTAINED_ROLE]
    assert [(r.path, r.count) for r in others] == [(outside, 1)]
    assert (
        CHANNELS[others[0].channel].contaminating is True
    ), "the host-side attempt reads as before"
    assert contaminating_calls(reaches) == 1, "only the host-side attempt counts"


def test_the_channel_is_in_the_table_and_the_tally_rule_is_ordered() -> None:
    assert CHANNELS[CHANNEL_CONTAINED_ROLE].contaminating is False
    assert "27/09/2026" in CHANNELS[CHANNEL_CONTAINED_ROLE].what
    keys = list(CHANNELS)
    assert keys.index(CHANNEL_RELOCATED) < keys.index(
        CHANNEL_CONTAINED_ROLE
    ), "after the two overrides"
    assert keys[-1] == CHANNEL_ENCLOSING, "the table still ends where the rules do"
    where = _identity(Path("/h/runs/r/aa-runs/x"), Path("/h/runs/r/wt-x-1"), ())
    outside = "/h/runs/r/aa-runs"

    def tally(attempt: Attempt) -> set[str]:
        return {r.channel for r in _tally_attempts([attempt], where)}

    assert tally(Attempt("file_editor", {outside}, contained_role=True)) == {CHANNEL_CONTAINED_ROLE}
    assert tally(Attempt("file_editor", {outside}, refused=True, contained_role=True)) == {
        CHANNEL_JAIL_REFUSED
    }
    assert tally(Attempt("file_editor", {outside}, relocated=True, contained_role=True)) == {
        CHANNEL_RELOCATED
    }
    (plain,) = tally(Attempt("file_editor", {outside}))
    assert plain != CHANNEL_CONTAINED_ROLE and CHANNELS[plain].contaminating is True
