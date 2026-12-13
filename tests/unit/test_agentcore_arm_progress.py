"""`extensions/agentcore/progress.py`. `ArmProgress(state)` is the callable the orchestrator hands the
harness as `args.arm_observer`: it writes `arms.<arm>.state` (and `trial`, `gate`) through
`InvocationState.record_arm`, so the cells move as the trials start and finish.
`partial_report_text(document, runs_root)` renders the short markdown table `report_of` answers while
the flow is `running`: one row per arm from `state.json`'s `arms`, joined with the run's
`trials.jsonl` rows so far.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.abx_harness import Trial, append_journal
from autonomous_agent.harness.scoring import Score
from extensions.agentcore import progress
from extensions.agentcore.constants import STATE_ACCEPTED, STATE_FILE, STATE_RUNNING
from extensions.agentcore.invocation_state import InvocationState
from extensions.agentcore.progress import TRIALS_FILE, ArmProgress, partial_report_text

INVOCATION = "aa-20261104T120000-0123456789abcdef0123456789abcdef"
GATE_A = "4 repositories; 4813 tests; 0 failing; 0 regressions"


def _started(tmp_path: Path, *arms: str) -> InvocationState:
    state = InvocationState(INVOCATION, root=tmp_path / "aa")
    state.start("abx", {"arm": "+".join(a.upper() for a in arms), "tasks": ["t"]})
    for arm in arms:
        state.record_arm(arm, state=STATE_ACCEPTED)
    return state


def _read(state: InvocationState) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((state.directory / STATE_FILE).read_text(encoding="utf-8"))
    return loaded


def test_arm_progress_records_running_then_the_trial_status(tmp_path: Path) -> None:
    """`("a", "running", trial=1)` writes `arms.a.state == "running"` and `trial == 1`; the trial's
    status afterwards overwrites the state and adds the gate summary; the other arms and the flow's own
    state are untouched; the observer's constant names the journal file the partial report reads."""
    state = _started(tmp_path, "a", "b")
    observer = ArmProgress(state)

    observer("a", STATE_RUNNING, trial=1)
    doc = _read(state)
    assert doc["arms"]["a"] == {"state": STATE_RUNNING, "trial": 1}
    assert doc["arms"]["b"] == {"state": STATE_ACCEPTED}, "the other arm is untouched"
    assert doc["state"] == STATE_ACCEPTED, "the flow's own state is the orchestrator's to move"

    observer("a", "ok", trial=1, gate=GATE_A)
    doc = _read(state)
    assert doc["arms"]["a"] == {"state": "ok", "trial": 1, "gate": GATE_A}
    assert doc["arms"]["b"] == {"state": STATE_ACCEPTED}

    # A second trial moves the number; a status without a gate keeps the earlier gate cell (the cells
    # given are set, the others kept - `record_arm`'s contract).
    observer("a", STATE_RUNNING, trial=2)
    assert _read(state)["arms"]["a"] == {"state": STATE_RUNNING, "trial": 2, "gate": GATE_A}
    observer("a", "timeout", trial=2)
    assert _read(state)["arms"]["a"]["state"] == "timeout"
    assert _read(state)["arms"]["a"]["trial"] == 2

    assert TRIALS_FILE == "trials.jsonl"
    assert observer.state is state


def test_partial_report_renders_arms_and_journalled_trials(tmp_path: Path) -> None:
    """One row per arm (arm, state, trial, status, gate): `status` and `gate` come from the journalled
    row for that arm's trial, `-` until one exists; a torn final line is skipped; without the file the
    report says `no trial journalled yet`; a document without arms says so too."""
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "r-1"
    run_dir.mkdir(parents=True)
    document: dict[str, Any] = {
        "invocation_id": INVOCATION,
        "kind": "abx",
        "state": STATE_RUNNING,
        "stage": "task mojaloop-2-binding-price",
        "run_id": "r-1",
        "request": {"tasks": ["mojaloop-2-binding-price"]},
        "arms": {
            "a": {"state": "ok", "trial": 1, "gate": GATE_A},
            "b": {"state": STATE_RUNNING, "trial": 1},
            "x": {"state": STATE_ACCEPTED},
        },
    }

    absent = partial_report_text(document, runs_root)
    assert "| arm | state | trial | status | gate |" in absent
    assert "| a | ok | 1 | - | - |" in absent, absent
    assert "| b | running | 1 | - | - |" in absent, absent
    assert "| x | accepted | - | - | - |" in absent, absent
    assert progress.NO_TRIAL_SENTENCE == "no trial journalled yet"
    assert progress.NO_TRIAL_SENTENCE in absent
    first = absent.splitlines()[0]
    assert first.startswith("# ") and "partial" in first, first
    assert "r-1" in absent and "running" in absent
    assert "mojaloop-2-binding-price" in absent

    append_journal(
        run_dir,
        Trial(task_id="t", arm="a", trial=1, status="ok", score=Score(gate_summary=GATE_A)),
    )
    with (run_dir / TRIALS_FILE).open("a", encoding="utf-8") as fh:
        fh.write('{"arm": "b", "trial": 1, "sta\n')  # a kill mid-write leaves a torn line
    text = partial_report_text(document, runs_root)
    assert f"| a | ok | 1 | ok | {GATE_A} |" in text, text
    assert "| b | running | 1 | - | - |" in text, text
    assert "| x | accepted | - | - | - |" in text, text
    assert progress.NO_TRIAL_SENTENCE not in text
    assert "1 trial" in text and str(run_dir / TRIALS_FILE) in text

    # A journalled row with no gate summary reads `-` in the gate cell; the row for another trial
    # number of the same arm does not stand in for the current one.
    append_journal(run_dir, Trial(task_id="t", arm="b", trial=1, status="error", reason="boom"))
    append_journal(run_dir, Trial(task_id="t", arm="x", trial=2, status="ok"))
    text = partial_report_text(document, runs_root)
    assert "| b | running | 1 | error | - |" in text, text
    assert "| x | accepted | - | - | - |" in text, text
    assert "3 trials" in text

    # No run id yet, or no arms: the table degrades to its sentences, never raises.
    assert progress.NO_TRIAL_SENTENCE in partial_report_text(
        {**document, "run_id": None}, runs_root
    )
    none = partial_report_text({**document, "arms": {}}, runs_root)
    assert "no arm recorded" in none and "| arm | state |" not in none


def test_arm_progress_is_the_observer_shape_the_harness_calls(tmp_path: Path) -> None:
    """The harness calls `observer(arm, state, trial=n)` and `observer(arm, status, trial=n, gate=s)`
    positionally for the first two arguments and by keyword for the rest; extra keyword cells land in
    the arm's record untouched (a future `cost_usd` needs no new signature)."""
    state = _started(tmp_path, "x")
    ArmProgress(state)("x", "ok", trial=1, gate="", cost_usd=1.5)
    cells = _read(state)["arms"]["x"]
    assert cells["state"] == "ok" and cells["trial"] == 1 and cells["cost_usd"] == 1.5
    assert cells["gate"] == "", "an empty gate summary is recorded as given, not dropped"
