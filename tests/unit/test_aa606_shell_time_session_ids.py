"""`x.shell_time` counts a tailed copy once under a session-id container name.

On AgentCore the run trace's tailed copy carries the session id as `container`
(`<prefix>-child-S-1-1-<hex>`), which does not reduce to the agent directory (`child-S-1-1`) the
session's own record is read under. The session's `launch.json` names that id (`launch_id`), and
the dedupe key reads it, so a shell call is counted once.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import _shell_time

HEX_A = "0123456789abcdef0123456789abcdef"
HEX_B = "fedcba9876543210fedcba9876543210"


def _result(role: str, seq: int, elapsed: float, **extra: Any) -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": role,
        "seq": seq,
        "tool": "sandbox_shell",
        "ok": True,
        "elapsed_s": elapsed,
        **extra,
    }


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _session(x_dir: Path, agent: str, launch_id: str | None, events: list[dict[str, Any]]) -> None:
    _write(x_dir / "agents" / agent / "trace.jsonl", events)
    if launch_id is not None:
        (x_dir / "agents" / agent / "launch.json").write_text(
            json.dumps({"launch_id": launch_id}), encoding="utf-8"
        )


def test_a_tailed_copy_under_a_session_id_container_is_counted_once(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    session = f"syn-task-child-S-1-1-{HEX_A}"
    own = [_result("developer[S-1]", 3, 2.0), _result("developer[S-1]", 4, 3.0)]
    _write(
        x_dir / "trace.jsonl",
        [dict(e, container=session, run_seq=10 + i) for i, e in enumerate(own)],
    )
    _session(x_dir, "child-S-1-1", session, own)

    assert _shell_time(x_dir) == {"developer[S-1]": {"calls": 2, "seconds": 5.0}}


def test_two_sessions_of_one_role_with_the_same_seq_are_counted_twice(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    first, second = f"syn-task-child-S-1-1-{HEX_A}", f"syn-task-child-S-1-2-{HEX_B}"
    _write(
        x_dir / "trace.jsonl",
        [
            _result("developer[S-1]", 3, 2.0, container=first, run_seq=10),
            _result("developer[S-1]", 3, 4.0, container=second, run_seq=20),
        ],
    )
    _session(x_dir, "child-S-1-1", first, [_result("developer[S-1]", 3, 2.0)])
    _session(x_dir, "child-S-1-2", second, [_result("developer[S-1]", 3, 4.0)])

    assert _shell_time(x_dir) == {"developer[S-1]": {"calls": 2, "seconds": 6.0}}


def test_the_local_layout_is_unchanged(tmp_path: Path) -> None:
    """A docker container is named `aa-<run>-<agent directory>`; no `launch_id` is needed."""
    x_dir = tmp_path / "task-x-1"
    container = f"aa-{x_dir.name}-child-S-1-1"
    own = [_result("developer[S-1]", 3, 2.0)]
    _write(
        x_dir / "trace.jsonl",
        [dict(own[0], container=container, run_seq=7), _result("developer", 1, 1.5)],
    )
    _session(x_dir, "child-S-1-1", None, own)

    assert _shell_time(x_dir) == {
        "developer[S-1]": {"calls": 1, "seconds": 2.0},
        "developer": {"calls": 1, "seconds": 1.5},
    }
