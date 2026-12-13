"""`flow_facts`: per-repository landings and shell time.

Every `x.storage.landed` entry carries `repos` — the `efs/landed` event's per-repository results
projected to `{repo, applied, files}`, `[]` for a single tree — and `x.shell_time` gives per role the
shell calls and their summed `elapsed_s` from the shell tools' `tool`/`result` events, a tailed copy in
the run's trace and the session's own record counted once by `(container, role, seq)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.unit.test_flow_facts_multirepo import TASK, _jsonl, _run

X_DIR = f"{TASK}-x-1"


def _x_dir(run: Path) -> Path:
    return run / "aa-runs" / X_DIR


def _result(role: str, seq: int, elapsed: Any, tool: str = "sandbox_shell") -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": role,
        "seq": seq,
        "tool": tool,
        "elapsed_s": elapsed,
    }


def test_landed_entries_carry_the_per_repository_results(tmp_path: Path) -> None:
    run = _run(tmp_path)
    multi = {
        "node": "efs",
        "phase": "landed",
        "role": "developer[S-1]",
        "story": "S-1",
        "patch": "/runs/agents/child-S-1-1/story.patch",
        "applied": False,
        "files": 3,
        "repos": [
            {"repo": "svc-a", "applied": True, "files": 3, "skipped_identical": ["x"]},
            {"repo": "svc-b", "applied": False, "files": 0, "error": "conflict"},
        ],
    }
    single = {
        "node": "efs",
        "phase": "landed",
        "role": "developer[S-2]",
        "story": "S-2",
        "patch": "/runs/agents/child-S-2-1/story.patch",
        "applied": True,
        "files": 1,
    }
    _jsonl(_x_dir(run) / "trace.jsonl", [multi, single])
    landed = flow_facts.collect(run)["x"]["storage"]["landed"]
    assert landed[0]["repos"] == [
        {"repo": "svc-a", "applied": True, "files": 3},
        {"repo": "svc-b", "applied": False, "files": 0},
    ]
    assert landed[1]["repos"] == []


def test_shell_time_sums_per_role_and_counts_a_tailed_copy_once(tmp_path: Path) -> None:
    run = _run(tmp_path)
    x = _x_dir(run)
    container = f"aa-{X_DIR}-child-S-1-1"
    (x / "agents" / "child-S-1-1").mkdir(parents=True)
    own = [_result("developer[S-1]", 3, 12.25), _result("developer[S-1]", 5, 0.5, tool="shell")]
    # The session's own record names no container: its agent directory is the same short name.
    _jsonl(x / "agents" / "child-S-1-1" / "trace.jsonl", own)
    _jsonl(
        x / "trace.jsonl",
        [
            # The dispatcher's tailed copies: the same events, with `container` and `run_seq`.
            *({**e, "container": container, "run_seq": i} for i, e in enumerate(own)),
            _result("developer[integration]", 7, 30.04),
            _result("developer[integration]", 8, 1.0, tool="host_shell"),
            # Not counted: not a shell tool, not a result. A shell result with a non-numeric elapsed
            # is counted `untimed`, never into `calls` / `seconds`.
            _result("developer[integration]", 9, 99.0, tool="sandbox_file_editor"),
            {**_result("developer[integration]", 10, 99.0), "phase": "attempt"},
            _result("developer[integration]", 11, "slow"),
            _result("developer[integration]", 12, True),
        ],
    )
    shell_time = flow_facts.collect(run)["x"]["shell_time"]
    assert shell_time == {
        "developer[S-1]": {"calls": 2, "seconds": 12.8},
        "developer[integration]": {"calls": 2, "seconds": 31.0, "untimed": 2},
    }


def test_shell_time_is_none_without_a_shell_result(tmp_path: Path) -> None:
    # The fixture's trace holds a shell `attempt` only, never a `result`.
    assert flow_facts.collect(_run(tmp_path))["x"]["shell_time"] is None
