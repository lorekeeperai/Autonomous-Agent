"""The closing summary of an arm run says what the gate verified whenever it verified fewer
repositories than the arm changed - on the local console and in the hosted flow's closing lines."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.harness.abx_harness import Trial, append_journal
from autonomous_agent.harness.run_closing import closing_lines, gate_coverage_note, summary_lines
from autonomous_agent.harness.scoring import Score
from extensions.agentcore import client
from extensions.agentcore.invocation_state import InvocationState

PARTIAL = {"changed": 3, "verified": 0, "unmeasured": ["a", "b"], "no_tests": ["c"]}
PARTIAL_NOTE = "gate verified 0 of 3 changed repositories (unmeasured: a, b; no tests: c)"
SUMMARY = (
    "3 repositories; 0 tests; 0 failing; 0 regressions; 2 not gated; 2 unmeasured; "
    "verified 0 of 3 changed repositories"
)


def _trial(arm: str, gate: dict[str, Any] | None, number: int = 1) -> Trial:
    trial = Trial(arm=arm, trial=number, task_id="t", status="ok")
    detail: dict[str, Any] = {} if gate is None else {"gate": gate}
    trial.score = Score(detail=detail, gate_ran=gate is not None, gate_summary=SUMMARY)
    return trial


def _run(tmp_path: Path, *trials: Trial) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for trial in trials:
        append_journal(tmp_path, trial)
    return tmp_path


def _arm_line(lines: list[str], letter: str) -> str:
    return next(line for line in lines if line.startswith(f"  arm {letter}: "))


def test_the_note_names_the_count_and_the_repositories_left_out() -> None:
    assert gate_coverage_note(_trial("b", {"coverage": PARTIAL}).score) == PARTIAL_NOTE
    counted = {"changed": 2, "verified": 1, "unmeasured": [], "no_tests": []}
    assert (
        gate_coverage_note(_trial("b", {"coverage": counted}).score)
        == "gate verified 1 of 2 changed repositories"
    )
    unmeasured = {"changed": 2, "verified": 1, "unmeasured": ["a"]}
    assert (
        gate_coverage_note(_trial("b", {"coverage": unmeasured}).score)
        == "gate verified 1 of 2 changed repositories (unmeasured: a)"
    )


def test_there_is_no_note_for_a_fully_verified_change_or_a_row_without_coverage() -> None:
    full = {"changed": 3, "verified": 3, "unmeasured": [], "no_tests": []}
    assert gate_coverage_note(_trial("b", {"coverage": full}).score) is None
    assert gate_coverage_note(_trial("b", {"ran": True}).score) is None
    assert gate_coverage_note(_trial("b", None).score) is None
    assert gate_coverage_note(_trial("b", {"coverage": "3 of 3"}).score) is None
    assert gate_coverage_note(_trial("b", {"coverage": {"changed": "3"}}).score) is None
    assert gate_coverage_note(None) is None
    assert gate_coverage_note(SimpleNamespace(detail=None)) is None


def test_the_summary_line_of_an_arm_ends_with_its_note() -> None:
    arm = SimpleNamespace(
        letter="B",
        status="ok",
        started_at=0.0,
        finished_at=981.0,
        x=None,
        bedrock_cost_usd=3.91,
        cost_usd=None,
        wall_clock_s=None,
    )
    inventory = SimpleNamespace(arms=(arm,), started_at=0.0, journal_end=981.0)
    plain = "  arm B: ok in 16:21 (981 s), list cost $3.91"
    assert summary_lines(inventory, lambda *_: [])[1] == plain
    assert summary_lines(inventory, lambda *_: [], {"B": PARTIAL_NOTE})[1] == (
        f"{plain} - {PARTIAL_NOTE}"
    )
    assert summary_lines(inventory, lambda *_: [], {"A": PARTIAL_NOTE})[1] == plain


def test_the_closing_lines_of_a_run_say_what_each_gate_verified(tmp_path: Path) -> None:
    full = {"changed": 2, "verified": 2, "unmeasured": [], "no_tests": []}
    run_dir = _run(
        tmp_path,
        _trial("a", {"coverage": full}),
        _trial("b", {"coverage": PARTIAL}),
    )
    lines = closing_lines(run_dir)
    assert lines[0] == "summary:"
    assert _arm_line(lines, "B").endswith(f" - {PARTIAL_NOTE}")
    assert "gate verified" not in _arm_line(lines, "A")
    assert sum("gate verified" in line for line in lines) == 1


def test_a_run_whose_gate_did_not_run_or_recorded_no_coverage_closes_as_before(
    tmp_path: Path,
) -> None:
    run_dir = _run(tmp_path, _trial("a", None), _trial("b", {"ran": True}))
    lines = closing_lines(run_dir)
    assert _arm_line(lines, "A") and _arm_line(lines, "B")
    assert not any("gate verified" in line for line in lines)


def test_the_note_is_the_one_of_the_arms_last_recorded_trial(tmp_path: Path) -> None:
    full = {"changed": 3, "verified": 3, "unmeasured": [], "no_tests": []}
    run_dir = _run(
        tmp_path,
        _trial("b", {"coverage": PARTIAL}, number=1),
        _trial("b", {"coverage": full}, number=2),
    )
    assert not any("gate verified" in line for line in closing_lines(run_dir))


def test_the_hosted_flow_ends_with_the_same_lines(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "run", _trial("b", {"coverage": PARTIAL}))
    closing = closing_lines(run_dir)
    state = InvocationState("aa-1", root=tmp_path / "state")
    state.start("abx", {})
    state.record_closing(closing)
    recorded = (state.read() or {})["closing"]
    printed: list[str] = []
    code = client._wait(
        lambda payload, session_id: {"state": "completed", "closing": recorded},
        "aa-1",
        0.0,
        printed.append,
        lambda s: None,
        clock=lambda: 0.0,
    )
    assert code == client.EXIT_OK
    assert any(line.endswith(f" - {PARTIAL_NOTE}") for line in printed)
