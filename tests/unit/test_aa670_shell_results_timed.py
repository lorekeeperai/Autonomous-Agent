"""Every `sandbox_shell` result is timed, the dump counts the untimed ones, and
`tool_errors.by_kind` knows `refused` and `timeout`.

Tool calls of one model turn run concurrently and their results arrive in any order, so the
recorder keeps a call's start per tool-use id, with the attempt's `seq`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.harness.flow_facts import _shell_time, _trace

SHELL = "sandbox_shell"


def _event(use_id: str | None, result: Any = None, name: str = SHELL) -> Any:
    tool_use: dict[str, Any] = {"name": name, "input": {}}
    if use_id is not None:
        tool_use["toolUseId"] = use_id
    return SimpleNamespace(tool_use=tool_use, result=result)


def _results(run_dir: Path) -> list[dict[str, Any]]:
    events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    return [e for e in events if e["node"] == "tool" and e["phase"] == "result"]


def test_concurrent_calls_of_one_turn_are_each_timed_with_their_own_seq(tmp_path: Path) -> None:
    ticks = iter([10.0, 11.0, 12.0, 20.0, 30.0, 40.0])
    ledger: dict[str, Any] = {"run_dir": str(tmp_path)}
    rec = RoleActivityRecorder("developer[S-1]", ledger, clock=lambda: next(ticks))
    # Three attempts before any result: one model turn's batch.
    for use_id in ("u1", "u2", "u3"):
        rec._before_tool_call(_event(use_id))
    # The results arrive in another order.
    for use_id in ("u2", "u1", "u3"):
        rec._after_tool_call(_event(use_id))
    results = _results(tmp_path)
    assert [e["elapsed_s"] for e in results] == [9.0, 20.0, 28.0]
    assert [e["seq"] for e in results] == [2, 1, 3], "each result carries its own attempt's seq"


def test_a_call_without_a_tool_use_id_is_still_timed(tmp_path: Path) -> None:
    ticks = iter([1.0, 1.5, 2.0, 4.0])
    ledger: dict[str, Any] = {"run_dir": str(tmp_path)}
    rec = RoleActivityRecorder("developer", ledger, clock=lambda: next(ticks))
    rec._before_tool_call(_event(None))
    rec._after_tool_call(_event(None))
    # A cancelled (refused) call and a call that timed out are results like any other.
    rec._before_tool_call(_event("u9"))
    rec._after_tool_call(
        _event("u9", {"status": "error", "content": [{"text": "may not - refusal 1 of 3"}]})
    )
    assert [e["elapsed_s"] for e in _results(tmp_path)] == [0.5, 2.0]


def _row(seq: int, ok: bool, **extra: Any) -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": "developer[S-1]",
        "seq": seq,
        "tool": SHELL,
        "ok": ok,
        **extra,
    }


def test_the_dump_files_refusals_and_timeouts_under_their_own_kinds(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    x_dir.mkdir()
    refusal = {
        "node": "guardrail",
        "phase": "refused",
        "role": "developer[S-1]",
        "tool": SHELL,
        "rule": "scope",
        "seq": 2,
    }
    rows = [
        _row(1, True, exit_code=0, elapsed_s=1.0),
        refusal,
        _row(2, False, error="role developer[S-1] may not build `mod-b`", elapsed_s=0.0),
        _row(
            3,
            False,
            error="Error: SandboxTimeoutError - Execution timed out after 120 seconds",
            elapsed_s=120.1,
        ),
        _row(4, False, error="warning on stderr", elapsed_s=0.2),
        _row(5, False, exit_code=2, error="boom", elapsed_s=0.3),
        # No refusal event for it (a tailed copy lost): the cancel text names the refusal.
        _row(6, False, error="may not search the whole filesystem - refusal 2 of 3; the 3rd ends"),
    ]
    (x_dir / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    trace = _trace(x_dir)
    assert trace is not None
    assert trace["tool_errors"]["by_kind"] == {
        "refused": 2,
        "timeout": 1,
        "stderr_only": 1,
        "non_zero_exit": 1,
    }


def test_shell_time_counts_the_untimed_results(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    x_dir.mkdir()
    rows = [
        _row(1, True, exit_code=0, elapsed_s=1.5),
        _row(2, True, exit_code=0),
        _row(3, True, exit_code=0),
        {**_row(1, True, exit_code=0), "role": "developer[S-2]"},
    ]
    (x_dir / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _shell_time(x_dir) == {
        "developer[S-1]": {"calls": 1, "seconds": 1.5, "untimed": 2},
        "developer[S-2]": {"calls": 0, "seconds": 0.0, "untimed": 1},
    }
