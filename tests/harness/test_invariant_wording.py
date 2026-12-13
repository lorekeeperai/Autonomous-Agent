"""Invariant wording: an unscored invariant is *not scored*, never a failure.

`Score.invariant_held` is three-valued - `True`,
`False`, or `None` for *not scored* - and a `None` must not fall into the failure list: the
Conclusion and Findings item 4 may say "**no** arm held the invariant" only of an arm scored
`False`, never of a task that declares no invariant.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.arm_run import render_report
from autonomous_agent.harness.scoring import Score
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

NO_INVARIANT = "the task declares no invariant"
NOT_SCORED = "the invariant could not be scored for any arm"
#: Every phrase that asserts a *failure* to hold. None may appear over an unscored arm.
FAILURE_PHRASES = (
    "no** arm held the invariant",
    "neither held the invariant",
    "did not hold the invariant",
    "held the invariant and arm",
)


def _trial(
    arm: str, *, invariants: dict[str, bool] | None = None, clean_gate: bool = False
) -> Trial:
    """A completed, comparable trial (billed tokens, so the Conclusion's ratio branch renders)."""
    return Trial(
        task_id="t",
        arm=arm,
        trial=1,
        status="ok",
        metrics=Metrics(
            wall_clock_s=100.0,
            cost_usd=1.0,
            usage=Usage(input_tokens=1000, output_tokens=1000, cache_read_tokens=1000),
        ),
        score=Score(invariants=invariants, gate_ran=clean_gate),
    )


def _report(tmp_path: Path, *, task: Task | None = None, **trials: Trial) -> str:
    return render_report(
        task=task or SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        trials={arm: [trial] for arm, trial in trials.items()},
        gate=Gate(enabled=False),
        model="us.anthropic.claude-fable-5-1",
        layout="multirepo",
        run_id="smoke",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 1800, "b": 1800, "x": 3900},
        deviations=[],
        started_at=0.0,
        arms=tuple(k for k in ("a", "b", "x") if k in trials),
    )


def _conclusion(body: str) -> str:
    lines = [ln for ln in body.splitlines() if ln.startswith("**Conclusion.**")]
    assert len(lines) == 1, lines
    return lines[0]


def _finding(body: str) -> str:
    """Findings item 4 - the one line that names the gate baseline."""
    lines = [ln for ln in body.splitlines() if "-test baseline with" in ln]
    assert len(lines) == 1, lines
    return lines[0]


def _both(body: str) -> tuple[str, str]:
    return _conclusion(body), _finding(body)


def _assert_no_failure_phrase(text: str) -> None:
    for phrase in FAILURE_PHRASES:
        assert phrase not in text, (phrase, text)


# --- no invariant declared, or not scored ---------------------------------------------------------


def test_no_invariant_three_arms_says_the_task_declares_none(tmp_path: Path) -> None:
    body = _report(tmp_path, a=_trial("a"), b=_trial("b"), x=_trial("x"))
    for sentence in _both(body):
        assert NO_INVARIANT in sentence, sentence
        _assert_no_failure_phrase(sentence)
    _assert_no_failure_phrase(body)


def test_no_invariant_two_arms_says_the_task_declares_none(tmp_path: Path) -> None:
    body = _report(tmp_path, b=_trial("b"), x=_trial("x"))
    for sentence in _both(body):
        assert NO_INVARIANT in sentence, sentence
    _assert_no_failure_phrase(body)
    # With a clean gate the all-clean sentence still says what the score axis holds.
    clean = _report(tmp_path, b=_trial("b", clean_gate=True), x=_trial("x", clean_gate=True))
    assert (
        "The instrument works end to end on both arms: both completed, both passed a gate that "
        "ran; the task declares no invariant." in _conclusion(clean)
    ), _conclusion(clean)


def test_a_declared_invariant_without_ground_truth_is_not_scored(tmp_path: Path) -> None:
    """`Score.invariants is None` under a task that *does* name a check: the pinned tree could not
    supply the ground truth (`GroundTruthUnavailable`), which is not "declares none" either."""
    task = dataclasses.replace(SAMPLE_TASK, invariant="allergen-reaches-order-path")
    body = _report(tmp_path, task=task, a=_trial("a"), b=_trial("b"), x=_trial("x"))
    for sentence in _both(body):
        assert NOT_SCORED in sentence, sentence
        assert NO_INVARIANT not in sentence, sentence
    _assert_no_failure_phrase(body)


# --- scored verdicts ------------------------------------------------------------------------------

HELD: dict[str, bool] = {"k": True}
BROKEN: dict[str, bool] = {"k": False}
Verdict = dict[str, bool] | None

THREE_ARM_CASES: list[tuple[tuple[Verdict, ...], str]] = [
    ((HELD, HELD, HELD), "all three arms held the invariant"),
    ((HELD, BROKEN, HELD), "2 of 3 arms held the invariant and arm B did not"),
    ((BROKEN, BROKEN, BROKEN), "**no** arm held the invariant"),
]


@pytest.mark.parametrize("scores, phrase", THREE_ARM_CASES)
def test_scored_verdicts_keep_their_wording_over_three_arms(
    tmp_path: Path, scores: tuple[dict[str, bool], ...], phrase: str
) -> None:
    sa, sb, sx = scores
    body = _report(
        tmp_path,
        a=_trial("a", invariants=sa),
        b=_trial("b", invariants=sb),
        x=_trial("x", invariants=sx),
    )
    for sentence in _both(body):
        assert phrase in sentence, (phrase, sentence)
        assert NO_INVARIANT not in sentence


TWO_ARM_CASES: list[tuple[tuple[Verdict, ...], str, str]] = [
    ((HELD, HELD), "both held the invariant", "both held the invariant"),
    (
        (BROKEN, HELD),
        "arm B did not hold the invariant",
        "arm X held the invariant and arm B did not",
    ),
    ((BROKEN, BROKEN), "neither held the invariant", "neither held the invariant"),
]


@pytest.mark.parametrize("scores, conclusion_phrase, finding_phrase", TWO_ARM_CASES)
def test_scored_verdicts_keep_their_wording_over_two_arms(
    tmp_path: Path,
    scores: tuple[dict[str, bool], ...],
    conclusion_phrase: str,
    finding_phrase: str,
) -> None:
    sb, sx = scores
    body = _report(tmp_path, b=_trial("b", invariants=sb), x=_trial("x", invariants=sx))
    conclusion, finding = _both(body)
    assert conclusion_phrase in conclusion, conclusion
    assert finding_phrase in finding, finding
    assert NO_INVARIANT not in body


def test_the_two_arm_all_clean_sentence_is_unchanged_when_both_held(tmp_path: Path) -> None:
    body = _report(
        tmp_path,
        b=_trial("b", invariants=HELD, clean_gate=True),
        x=_trial("x", invariants=HELD, clean_gate=True),
    )
    assert (
        "The instrument works end to end on both arms: both completed, both held the invariant, "
        "both passed a gate that ran." in _conclusion(body)
    ), _conclusion(body)


# --- mixed scoring --------------------------------------------------------------------------------

MIXED_CASES: list[tuple[tuple[Verdict, ...], str]] = [
    ((None, None, HELD), "arm X held the invariant (arm A and arm B not scored)"),
    ((HELD, None, HELD), "arm A and arm X held the invariant (arm B not scored)"),
    ((None, BROKEN, HELD), "1 of 2 arms held the invariant and arm B did not (arm A not scored)"),
    ((None, BROKEN, BROKEN), "**no** arm held the invariant (arm A not scored)"),
]


@pytest.mark.parametrize("scores, phrase", MIXED_CASES)
def test_a_mixed_scoring_names_the_unscored_arms(
    tmp_path: Path, scores: tuple[dict[str, bool] | None, ...], phrase: str
) -> None:
    sa, sb, sx = scores
    body = _report(
        tmp_path,
        a=_trial("a", invariants=sa),
        b=_trial("b", invariants=sb),
        x=_trial("x", invariants=sx),
    )
    for sentence in _both(body):
        assert phrase in sentence, (phrase, sentence)


def test_a_two_arm_mix_uses_the_generic_wording(tmp_path: Path) -> None:
    body = _report(tmp_path, b=_trial("b"), x=_trial("x", invariants=HELD))
    for sentence in _both(body):
        assert "arm X held the invariant (arm B not scored)" in sentence, sentence


# --- the Conclusion and the Finding agree ---------------------------------------------------------

#: The Conclusion's gate clause starts with an arm count; the Finding closes its bold before ", and".
_CONCLUSION_CLAUSE = re.compile(
    r"completed, (?P<clause>.*?), and (?:all \w+ arms|\*\*no\*\* arm|\d+ of \d+ arms) came back clean"
)
_FINDING_CLAUSE = re.compile(r"completed, (?P<clause>.*?)\*\*, and ")


def _clause(sentence: str, pattern: re.Pattern[str]) -> str:
    m = pattern.search(sentence)
    assert m, sentence
    return m.group("clause")


@pytest.mark.parametrize(
    "scores",
    [
        (None, None, None),
        (HELD, HELD, HELD),
        (HELD, BROKEN, HELD),
        (None, BROKEN, HELD),
        (None, None, HELD),
    ],
)
def test_the_conclusion_and_the_finding_agree(
    tmp_path: Path, scores: tuple[dict[str, bool] | None, ...]
) -> None:
    sa, sb, sx = scores
    body = _report(
        tmp_path,
        a=_trial("a", invariants=sa),
        b=_trial("b", invariants=sb),
        x=_trial("x", invariants=sx),
    )
    conclusion, finding = _both(body)
    assert _clause(conclusion, _CONCLUSION_CLAUSE) == _clause(finding, _FINDING_CLAUSE), (
        conclusion,
        finding,
    )


# --- the whole behaviour at once -------------------------------------------------------------------


def test_exit_criteria_invariant_wording(tmp_path: Path) -> None:
    """Checks the invariant wording as a whole: every case in one test."""
    assert abx_benchmark.NO_INVARIANT_DECLARED == NO_INVARIANT
    assert abx_benchmark.INVARIANT_NOT_SCORED == NOT_SCORED
    three = _report(tmp_path, a=_trial("a"), b=_trial("b"), x=_trial("x"))
    two = _report(tmp_path, b=_trial("b"), x=_trial("x"))
    for body in (three, two):
        for sentence in _both(body):
            assert NO_INVARIANT in sentence, sentence
        assert "no** arm held the invariant" not in body
        assert "neither held the invariant" not in body
    for three_scores, phrase in THREE_ARM_CASES + MIXED_CASES:
        sa, sb, sx = three_scores
        body = _report(
            tmp_path,
            a=_trial("a", invariants=sa),
            b=_trial("b", invariants=sb),
            x=_trial("x", invariants=sx),
        )
        for sentence in _both(body):
            assert phrase in sentence, (phrase, sentence)
    for two_scores, c_phrase, f_phrase in TWO_ARM_CASES:
        sb, sx = two_scores
        body = _report(tmp_path, b=_trial("b", invariants=sb), x=_trial("x", invariants=sx))
        conclusion, finding = _both(body)
        assert c_phrase in conclusion and f_phrase in finding, (conclusion, finding)
