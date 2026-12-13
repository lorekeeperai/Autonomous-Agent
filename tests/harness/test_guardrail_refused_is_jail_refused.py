"""An attempt the Guardrail refused is `jail_refused`, never a contaminating reach.

A hard refusal (a `guardrail`/`refused` event, e.g. for `file_editor view` of the worktree's
parent) raises before any `tool`/`result` is written, so the attempt carries no refused mark of its
own. The events below have the shape of such a trace.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.harness.arm_isolation import (
    CHANNEL_ENCLOSING,
    CHANNEL_JAIL_REFUSED,
    outside_reach_trace,
)


def _trace(tmp_path: Path, events: list[dict]) -> tuple[Path, Path]:
    worktree = Path(PARENT["path"]).joinpath("repo", "harness", "runs", "run-1", "wt-x-1")
    worktree.mkdir(parents=True)
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return trace, worktree


#: The refused path is the parent of the worktree; a test's parent is its `tmp_path`.
PARENT: dict[str, str] = {}


def _view(role: str, seq: int) -> dict:
    return {
        "node": "tool",
        "phase": "attempt",
        "role": role,
        "seq": seq,
        "tool": "file_editor",
        "args": {"command": "view", "path": PARENT["path"]},
    }


def _refused(role: str, seq: int) -> dict:
    return {
        "node": "guardrail",
        "phase": "refused",
        "role": role,
        "tool": "file_editor",
        "command": "view",
        "sub": None,
        "path": PARENT["path"],
        "rule": None,
        "count": 3,
        "of": 3,
        "hard": True,
        "cause": "GuardrailViolation",
        "seq": seq,
    }


def _channels(trace: Path, worktree: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for reach in outside_reach_trace(trace, worktree, contained_shell=True):
        out.setdefault(reach.channel, set()).add(reach.path)
    return out


import pytest


@pytest.fixture(autouse=True)
def _parent(tmp_path: Path) -> None:
    PARENT["path"] = str(tmp_path)


def test_a_guardrail_refused_view_is_jail_refused(tmp_path: Path) -> None:
    trace, worktree = _trace(
        tmp_path, [_view("developer[S-5]", 47), _refused("developer[S-5]", 47)]
    )
    channels = _channels(trace, worktree)
    assert CHANNEL_ENCLOSING not in channels
    assert PARENT["path"] in channels[CHANNEL_JAIL_REFUSED]


def test_the_refusal_is_matched_by_role_and_path_when_seq_drifts(tmp_path: Path) -> None:
    # A concurrent tool executor can stamp the guardrail event with a neighbouring number.
    trace, worktree = _trace(
        tmp_path, [_view("developer[S-5]", 47), _refused("developer[S-5]", 48)]
    )
    channels = _channels(trace, worktree)
    assert CHANNEL_ENCLOSING not in channels
    # Another role's refusal of the same path does not excuse this one.
    # (same trace location: the classifier derives the run from where the trace lives)
    trace.write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in [_view("developer[S-5]", 47), _refused("developer[S-6]", 47)]
        ),
        encoding="utf-8",
    )
    trace2, worktree2 = trace, worktree
    assert PARENT["path"] in _channels(trace2, worktree2).get(CHANNEL_ENCLOSING, set())


def test_an_unrefused_enclosing_attempt_still_counts(tmp_path: Path) -> None:
    trace, worktree = _trace(tmp_path, [_view("developer[S-5]", 47)])
    assert PARENT["path"] in _channels(trace, worktree)[CHANNEL_ENCLOSING]


def test_exit_criteria_guardrail_refused_is_jail_refused(tmp_path: Path) -> None:
    events = [
        _view("developer[S-5]", 47),
        _refused("developer[S-5]", 47),
        _view("developer[S-1]", 3),  # unrefused: still a reach
    ]
    trace, worktree = _trace(tmp_path, events)
    reaches = outside_reach_trace(trace, worktree, contained_shell=True)
    by_channel = {r.channel: r.count for r in reaches}
    assert by_channel.get(CHANNEL_JAIL_REFUSED) == 1
    assert by_channel.get(CHANNEL_ENCLOSING) == 1
