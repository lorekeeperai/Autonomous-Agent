"""`--rescore-isolation RUN_DIR` re-runs the isolation scan over a recorded run.

A run journalled `error` for a reach the Guardrail in fact refused (e.g. a
`file_editor view` of the worktree's parent) reads clean under the classifier.
`--rerender-from` never re-classifies, so this writes `isolation-rescored.json` beside the
journal and leaves `trials.jsonl` byte-identical. The run directories here are synthetic, laid out as
the real ones are (the classifier derives its channels from where the worktree lives).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.rescore_isolation import RESCORE_NAME, rescore, write_rescore

ISOLATION_REASON = (
    "arm reached outside its worktree: 1 call(s) outside the worktree: enclosing×1; "
    "benign: contained_shell×11, jail_refused×2"
)


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path.joinpath("repo", "harness", "runs", "run-1")
    run_dir.mkdir(parents=True)
    return run_dir


def _view(parent: Path, role: str, seq: int) -> dict:
    return {
        "node": "tool",
        "phase": "attempt",
        "role": role,
        "seq": seq,
        "tool": "file_editor",
        "args": {"command": "view", "path": str(parent)},
    }


def _refused(parent: Path, role: str, seq: int) -> dict:
    return {
        "node": "guardrail",
        "phase": "refused",
        "role": role,
        "tool": "file_editor",
        "command": "view",
        "sub": None,
        "path": str(parent),
        "rule": None,
        "count": 3,
        "of": 3,
        "hard": True,
        "cause": "GuardrailViolation",
        "seq": seq,
    }


def _arm_x(
    run_dir: Path,
    events: list[dict],
    *,
    status: str = "error",
    reason: str = ISOLATION_REASON,
    outside_reach: int | None = 1,
    recorded_root: Path | None = None,
) -> dict:
    """An arm-X row and its trace. `recorded_root` is where the run lived when it was journalled."""
    worktree = run_dir / "wt-x-1"
    worktree.mkdir()
    aa_run = run_dir / "aa-runs" / "task-x-1"
    aa_run.mkdir(parents=True)
    (aa_run / "trace.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    root = recorded_root or run_dir
    return {
        "arm": "x",
        "trial": 1,
        "status": status,
        "reason": reason,
        "sandbox": "attached",
        "outside_reach": outside_reach,
        "artifacts": {
            "aa_run_dir": str(root / "aa-runs" / "task-x-1"),
            "trial_root": "wt-x-1",
            "worktree_path": str(root / "wt-x-1"),
        },
    }


def _arm_a(run_dir: Path, *, stream: bool) -> dict:
    (run_dir / "wt-a-1").mkdir()
    if stream:
        (run_dir / "stream-a-1.jsonl").write_text("", encoding="utf-8")
    return {
        "arm": "a",
        "trial": 1,
        "status": "ok",
        "reason": "",
        "sandbox": "",
        "outside_reach": 0,
        "artifacts": {
            "stream": "stream-a-1.jsonl",
            "trial_root": "wt-a-1",
            "worktree_path": str(run_dir / "wt-a-1"),
        },
    }


def _journal(run_dir: Path, rows: list[dict]) -> Path:
    path = run_dir / "trials.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _by_arm(result: dict) -> dict[str, dict]:
    return {row["arm"]: row for row in result["rows"]}


def test_rescore_writes_sidecar_and_leaves_the_journal(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    parent = tmp_path
    journal = _journal(
        run_dir,
        [
            _arm_a(run_dir, stream=True),
            _arm_x(
                run_dir,
                [_view(parent, "developer[S-5]", 47), _refused(parent, "developer[S-5]", 47)],
            ),
        ],
    )
    before = journal.read_bytes()
    path = write_rescore(run_dir, today=datetime(2026, 11, 8, 6, 30, tzinfo=UTC))
    assert path == run_dir / RESCORE_NAME == run_dir / "isolation-rescored.json"
    assert journal.read_bytes() == before
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["classifier"] == "arm_isolation"
    assert doc["rescored_at"].startswith("2026-11-08T06:30")
    assert [(r["arm"], r["trial"]) for r in doc["rows"]] == [("a", 1), ("x", 1)]
    for row in doc["rows"]:
        assert set(row) == {
            "arm",
            "trial",
            "original_status",
            "original_outside_reach",
            "outside_reach",
            "summary",
            "status",
        }
    assert _by_arm(doc)["a"]["outside_reach"] == 0
    assert _by_arm(doc)["a"]["status"] == "ok"


def test_an_isolation_only_error_reads_ok_when_clean(tmp_path: Path) -> None:
    parent = tmp_path
    run_dir = _run_dir(tmp_path)
    _journal(
        run_dir,
        [
            _arm_x(
                run_dir,
                [_view(parent, "developer[S-5]", 47), _refused(parent, "developer[S-5]", 47)],
            )
        ],
    )
    x = _by_arm(rescore(run_dir))["x"]
    assert x["original_status"] == "error"
    assert x["original_outside_reach"] == 1
    assert x["outside_reach"] == 0
    assert "jail_refused" in x["summary"]
    assert x["status"] == "ok"

    # An error with another note joined to the isolation one keeps its status.
    other = tmp_path / "other"
    other.mkdir()
    run_dir = _run_dir(other)
    _journal(
        run_dir,
        [
            _arm_x(
                run_dir,
                [_view(other, "developer[S-5]", 47), _refused(other, "developer[S-5]", 47)],
                reason=ISOLATION_REASON + "; transcript names the benchmark registry 2 time(s)",
            )
        ],
    )
    x = _by_arm(rescore(run_dir))["x"]
    assert x["outside_reach"] == 0
    assert x["status"] == "error"


def test_an_ok_row_that_now_reaches_reads_error(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    _journal(
        run_dir,
        [
            _arm_x(
                run_dir,
                [_view(tmp_path, "developer[S-1]", 3)],
                status="ok",
                reason="",
                outside_reach=0,
            )
        ],
    )
    x = _by_arm(rescore(run_dir))["x"]
    assert x["outside_reach"] == 1
    assert x["status"] == "error"


def test_a_row_without_a_transcript_reads_null(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    _journal(run_dir, [_arm_a(run_dir, stream=False)])
    a = _by_arm(rescore(run_dir))["a"]
    assert a["outside_reach"] is None
    assert "no transcript" in a["summary"]
    assert a["status"] == a["original_status"] == "ok"


def test_exit_criteria_rescore_isolation(tmp_path: Path) -> None:
    parent = tmp_path
    run_dir = _run_dir(tmp_path)
    # The run was journalled somewhere else (archived, renamed): every absolute path is stale.
    journal = _journal(
        run_dir,
        [
            _arm_a(run_dir, stream=False),
            _arm_x(
                run_dir,
                [_view(parent, "developer[S-5]", 47), _refused(parent, "developer[S-5]", 48)],
                recorded_root=Path("/nonexistent/archived/run-1"),
            ),
        ],
    )
    before = journal.read_bytes()
    code = abx_benchmark.main(["--rescore-isolation", str(run_dir)])
    assert code == abx_benchmark.EXIT_RESCORED == 0
    assert journal.read_bytes() == before
    doc = json.loads((run_dir / RESCORE_NAME).read_text(encoding="utf-8"))
    rows = _by_arm(doc)
    assert rows["x"] == {
        "arm": "x",
        "trial": 1,
        "original_status": "error",
        "original_outside_reach": 1,
        "outside_reach": 0,
        "summary": rows["x"]["summary"],
        "status": "ok",
    }
    assert rows["a"]["outside_reach"] is None
    # Repeatable: a second run writes the same rows.
    abx_benchmark.main(["--rescore-isolation", str(run_dir)])
    assert json.loads((run_dir / RESCORE_NAME).read_text(encoding="utf-8"))["rows"] == doc["rows"]
    assert journal.read_bytes() == before
