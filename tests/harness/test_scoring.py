"""Tests for ``autonomous_agent.harness.scoring``: the score, and the pre-spend probe's manners.

The probe says nothing about a task that declares no invariant and never raises, whatever a
scorer does. The score's derived figures - correct recall, the services the gate has no verdict
for, the over-reach count and its notes - are computed from a diff and the gate's per-service
verdict.

Free: no corpus, no network, no container and no model call.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness.scoring import (
    NO_RATIONALE_RECORDED,
    OVERREACH_NOTES,
    DiffStats,
    Score,
    diff_stats_by_service,
    invariant_ground_truth_refusal,
    overreach_note,
)

#: A SHA no repository contains.
ABSENT_SHA = "deadbeef" * 5


def test_the_probe_says_nothing_about_a_task_that_declares_no_invariant(tmp_path: Path) -> None:
    """It must not refuse a run it has no opinion about: a task may declare no invariant."""
    assert invariant_ground_truth_refusal("", tmp_path, ABSENT_SHA) == ""
    # An unregistered name is `missing_scorer`'s refusal to make, not this one's.
    assert invariant_ground_truth_refusal("no-such-invariant", tmp_path, ABSENT_SHA) == ""


def test_the_probe_never_raises_whatever_the_scorer_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A guard that raises is worse than the fault it guards: this one runs immediately before a
    paid generation starts."""
    from autonomous_agent.harness import scoring

    monkeypatch.setitem(
        scoring.INVARIANTS, "boom", lambda *a, **k: (_ for _ in ()).throw(OSError("disk gone"))
    )
    refusal = invariant_ground_truth_refusal("boom", tmp_path, ABSENT_SHA)
    assert "OSError" in refusal and "disk gone" in refusal


# --- correctness, overreach and the two-sentence note -------------------------
#
# Plain dataclass-level tests: the per-service verdict is read from the dict shape of
# `Score.detail["gate"]["by_service"]` - `{module: {built, compiled, tests, failures, regressions,
# newly_passing}}` - and never from a `maven.GateResult`, so a journal loaded from disk is scoreable
# without a gate object. No git fixture is needed for any of these.


def _sentences(text: str) -> list[str]:
    """Split by the rule the note is bounded with: a sentence ends at `. `, `! `, `? ` or end."""
    return [part for part in re.split(r"(?<=[.!?]) ", text) if part]


def _verdicts(**entries: dict[str, Any]) -> dict[str, Any]:
    """A `detail` carrying a hand-written `by_service`, the way `_apply_gate` journals one."""
    return {"gate": {"ran": True, "by_service": entries}}


def test_correct_recall_counts_only_built_and_clean_touched_services() -> None:
    """**The acceptance case, verbatim.** `a` is `built == "failure"` yet compiled - under `-fae` a
    module red at the baseline reports FAILURE and still compiled - so `built == "success"` is not
    the bar; `b` compiled but regressed a test, so it is touched, not correct."""
    score = Score(
        touched=["a", "b"],
        expected=["a", "b", "c"],
        detail={
            "gate": {
                "by_service": {
                    "a": {"built": "failure", "compiled": True, "regressions": []},
                    "b": {"built": "success", "compiled": True, "regressions": ["T#t"]},
                }
            }
        },
    )
    assert score.correct_touched == ["a"]
    assert score.correct_recall == 0.333
    assert score.recall == 0.667, "recall is unchanged: a touch count, not a correctness claim"
    assert score.unverified_touched == [], "both have a verdict; neither is unverified"
    assert score.overreach == [] and score.overreach_count == 0

    # Tolerance for a thinner entry: no `compiled` key reads as `built == "success"`, and no
    # `regressions` key reads as none.
    thin = Score(
        touched=["a", "b"],
        expected=["a", "b"],
        detail=_verdicts(a={"built": "success"}, b={"built": "failure"}),
    )
    assert thin.correct_touched == ["a"]
    assert (
        thin.unverified_touched == []
    ), "`b` has a verdict - it did not compile - so it is not unverified"
    assert thin.correct_recall == 0.5

    # A correct service outside `expected` is overreach, and does not raise the recall it is not in.
    clean_overreach = Score(
        touched=["a", "z"],
        expected=["a", "b"],
        detail=_verdicts(
            a={"built": "success", "compiled": True, "regressions": []},
            z={"built": "success", "compiled": True, "regressions": []},
        ),
    )
    assert clean_overreach.correct_touched == ["a", "z"]
    assert clean_overreach.correct_recall == 0.5
    assert clean_overreach.overreach == ["z"] and clean_overreach.overreach_count == 1


def test_correct_recall_is_none_without_a_per_service_verdict() -> None:
    """Three populations with no verdict, and `None` - never `0.0` - for each of them."""
    # A journal row of a gate that ran and compiled, written without `by_service`.
    old_journal = Score(
        touched=["a"],
        expected=["a"],
        gate_ran=True,
        compiled=True,
        detail={"gate": {"ran": True, "compiled": True, "regressions": [], "no_regressions": True}},
    )
    assert old_journal.correct_touched is None
    assert old_journal.correct_recall is None
    assert old_journal.unverified_touched == [], "no verdict at all is not a list of unverified"
    assert old_journal.recall == 1.0, "the touch count is still there beside it"

    # The gate did not run: nothing wrote `detail["gate"]` at all...
    not_run = Score(touched=["a"], expected=["a"])
    assert not_run.correct_touched is None and not_run.correct_recall is None
    assert not_run.unverified_touched == []
    # ...or it wrote one saying so, with the empty `by_service` `run_gate` leaves on that path.
    could_not_run = Score(
        touched=["a"], expected=["a"], detail={"gate": {"ran": False, "by_service": {}}}
    )
    assert could_not_run.correct_touched is None and could_not_run.correct_recall is None

    # The task declares no `expect_touched`: the verdict exists, the ratio has no denominator.
    no_expected = Score(
        touched=["a"],
        expected=[],
        detail=_verdicts(a={"built": "success", "compiled": True, "regressions": []}),
    )
    assert no_expected.correct_touched == ["a"]
    assert no_expected.correct_recall is None
    assert no_expected.recall is None


def test_unverified_touched_names_the_services_the_gate_has_no_verdict_for() -> None:
    """Absent from `by_service`, `skipped`, or `unknown`: touched, and nothing can be said."""
    score = Score(
        touched=["d", "c", "b", "a", "e"],
        expected=["a", "b", "c", "d", "e"],
        detail=_verdicts(
            a={"built": "success", "compiled": True, "regressions": []},
            b={"built": "skipped", "compiled": False, "regressions": []},
            c={"built": "unknown", "compiled": False, "regressions": []},
            e={"built": "failure", "compiled": False, "regressions": []},
            # `d` is absent: touched, but the reactor never named it.
        ),
    )
    assert score.unverified_touched == ["b", "c", "d"]
    assert score.correct_touched == ["a"]
    assert "e" not in score.unverified_touched, "did not compile is a verdict, not an absence"
    assert score.correct_recall == 0.2

    # `[]` when there is no per-service verdict at all - `correct_touched` is None, not [].
    assert Score(touched=["a"], expected=["a"]).unverified_touched == []


def test_overreach_count_is_the_length_of_overreach() -> None:
    score = Score(touched=["a", "y", "x", "x"], expected=["a", "b"])
    assert score.overreach == ["x", "y"]
    assert score.overreach_count == 2
    assert Score(touched=["a"], expected=["a", "b"]).overreach_count == 0
    assert Score().overreach_count == 0
    # Independent of the gate: an overreach service counts whether or not it compiled.
    gated = Score(
        touched=["a", "x"],
        expected=["a"],
        detail=_verdicts(x={"built": "success", "compiled": True, "regressions": []}),
    )
    assert gated.overreach_count == 1


THREE_SERVICE_DIFF = (
    "diff --git a/ts-a/src/A.java b/ts-a/src/A.java\n"
    "index 1111111..2222222 100644\n"
    "--- a/ts-a/src/A.java\n"
    "+++ b/ts-a/src/A.java\n"
    "@@ -1,2 +1,3 @@\n"
    " context\n"
    "+added one\n"
    "+added two\n"
    "-removed one\n"
    "\\ No newline at end of file\n"
    "diff --git a/ts-a/src/B.java b/ts-a/src/B.java\n"
    "--- a/ts-a/src/B.java\n"
    "+++ b/ts-a/src/B.java\n"
    "@@ -1 +1 @@\n"
    "+x\n"
    "diff --git a/ts-b/pom.xml b/ts-b/pom.xml\n"
    "--- a/ts-b/pom.xml\n"
    "+++ b/ts-b/pom.xml\n"
    "@@ -1,2 +0,0 @@\n"
    "-y\n"
    "-z\n"
    "diff --git a/ts-c/gone.txt b/ts-c/gone.txt\n"
    "deleted file mode 100644\n"
    "--- a/ts-c/gone.txt\n"
    "+++ /dev/null\n"
    "@@ -1 +0,0 @@\n"
    "-gone\n"
    "--- /dev/null\n"
    "+++ ts-c/new.txt\n"
    "@@ -0,0 +1 @@\n"
    "+new\n"
)


def test_diff_stats_by_service_counts_files_and_lines_per_service() -> None:
    """Files per service in first-seen order, `+`/`-` body lines per service, headers excluded."""
    stats = diff_stats_by_service(THREE_SERVICE_DIFF)
    assert set(stats) == {"ts-a", "ts-b", "ts-c"}
    assert stats["ts-a"] == DiffStats(
        files=("ts-a/src/A.java", "ts-a/src/B.java"), added=3, removed=1
    )
    assert stats["ts-b"] == DiffStats(files=("ts-b/pom.xml",), added=0, removed=2)
    # A deletion has `+++ /dev/null` and is counted under its `--- a/<path>` service; a header
    # without the `b/` prefix is still a header.
    assert stats["ts-c"] == DiffStats(files=("ts-c/gone.txt", "ts-c/new.txt"), added=1, removed=1)
    # `--- ` and `+++ ` lines are headers, never a removed or an added line: `ts-b` has three
    # header lines and two removed lines, and reads 0/2.
    assert stats["ts-b"].added == 0

    assert diff_stats_by_service("") == {}
    # The same file twice in one diff (two hunks under two headers) is one file.
    twice = "+++ b/ts-a/x.java\n+1\n+++ b/ts-a/x.java\n+2\n"
    assert diff_stats_by_service(twice) == {
        "ts-a": DiffStats(files=("ts-a/x.java",), added=2, removed=0)
    }


def test_an_overreach_note_is_at_most_two_sentences_and_says_what_and_why() -> None:
    """Sentence one is *what* (from the diff and the gate), sentence two is *why* (the arm's own
    account, labelled unverified) - and there is never a third."""
    five_files = DiffStats(
        files=("ts-x/a.java", "ts-x/b.java", "ts-x/c.java", "ts-x/d.java", "ts-x/e.java"),
        added=12,
        removed=3,
    )
    clean = {"built": "success", "compiled": True, "regressions": [], "tests": 4, "failures": 0}
    notes: list[str] = []

    # With a rationale, a gate entry, and more than three files.
    note = overreach_note(
        "ts-x",
        five_files,
        clean,
        "Added the allergen field to the shared entity.\nIt is read downstream. Third sentence.",
    )
    notes.append(note)
    what, why = _sentences(note)
    assert what == (
        "5 files changed (+12/\u22123) in `ts-x`: ts-x/a.java, ts-x/b.java, ts-x/c.java and 2 more; "
        "gate: compiled, no regressions."
    )
    assert why == (
        "Rationale (the arm's account, unverified): Added the allergen field to the shared entity."
    )

    # Without a rationale, and with no gate entry (the service is outside the task's modules).
    for empty in ("", "   \n"):
        note = overreach_note(
            "ts-y", DiffStats(files=("ts-y/pom.xml",), added=1, removed=1), None, empty
        )
        notes.append(note)
        what, why = _sentences(note)
        assert what == (
            "1 file changed (+1/\u22121) in `ts-y`: ts-y/pom.xml; "
            "gate: not built by the gate (outside the task's modules)."
        )
        assert why == NO_RATIONALE_RECORDED
    assert NO_RATIONALE_RECORDED == "No rationale is recorded in the trial's artifacts."

    # A long, multi-sentence rationale: only its first sentence, cut at 160 characters with `…`,
    # inner newlines stripped - so the quote itself cannot smuggle in a third sentence.
    long_first = " ".join(["because"] * 60) + "\nand so on"  # one sentence, no terminator, > 160
    note = overreach_note(
        "ts-z",
        DiffStats(files=("ts-z/a", "ts-z/b", "ts-z/c"), added=0, removed=7),
        {"built": "failure", "compiled": True, "regressions": ["T#a", "T#b"]},
        long_first + ". Second sentence! Third?",
    )
    notes.append(note)
    what, why = _sentences(note)
    assert (
        what
        == "3 files changed (+0/\u22127) in `ts-z`: ts-z/a, ts-z/b, ts-z/c; gate: compiled, 2 regressions."
    )
    prefix = "Rationale (the arm's account, unverified): "
    assert why.startswith(prefix) and why.endswith("\u2026.")
    quoted = why[len(prefix) : -1]
    assert len(quoted) <= 160 and "\n" not in quoted
    assert "Second" not in why and "Third" not in why

    # A rationale whose first sentence ends with `!` or `?` is quoted to that boundary.
    note = overreach_note(
        "ts-w",
        DiffStats(files=("ts-w/a",), added=1, removed=0),
        {"built": "failure", "compiled": False, "regressions": []},
        "Why touch it? Because the key is read here.",
    )
    notes.append(note)
    what, why = _sentences(note)
    assert what.endswith("gate: did not compile.")
    assert why == "Rationale (the arm's account, unverified): Why touch it."

    # One regression is singular; a skipped module in the reactor is not a verdict either way.
    note = overreach_note(
        "ts-v",
        DiffStats(files=("ts-v/a",), added=1, removed=0),
        {"built": "success", "compiled": True, "regressions": ["T#t"]},
        "Needed for the build.",
    )
    notes.append(note)
    assert _sentences(note)[0].endswith("gate: compiled, 1 regression.")
    note = overreach_note(
        "ts-u", None, {"built": "skipped", "compiled": False, "regressions": []}, "Needed."
    )
    notes.append(note)
    assert (
        _sentences(note)[0]
        == "0 files changed (+0/\u22120) in `ts-u`; gate: not built by the gate (skipped in the reactor)."
    )

    for note in notes:
        assert len(_sentences(note)) <= 2, note
        assert note.endswith(".")
    assert OVERREACH_NOTES == "overreach_notes"


def test_score_round_trips_with_the_new_derived_keys_dropped() -> None:
    """`as_dict` emits the four derived keys; `from_dict` drops them and re-derives."""
    score = Score(
        invariants={"k": True},
        detail={
            "gate": {
                "ran": True,
                "by_service": {
                    "a": {"built": "success", "compiled": True, "regressions": []},
                    "x": {"built": "skipped", "compiled": False, "regressions": []},
                },
            },
            OVERREACH_NOTES: {
                "x": "1 file changed (+1/\u22120) in `x`; gate: not built by the gate (skipped in the reactor). "
                + NO_RATIONALE_RECORDED
            },
        },
        touched=["a", "x"],
        expected=["a", "b"],
        gate_ran=True,
        compiled=True,
        regressions=[],
        gate_summary="ok",
    )
    payload = score.as_dict()
    assert payload["correct_recall"] == 0.5
    assert payload["correct_touched"] == ["a"]
    assert payload["unverified_touched"] == ["x"]
    assert payload["overreach_count"] == 1
    # The other derived keys are there too.
    assert payload["recall"] == 0.5 and payload["overreach"] == ["x"]
    assert payload["invariant_held"] is True and payload["no_regressions"] is True

    assert Score.from_dict(payload) == score
    # ...and the same through JSON, which is how a journal row travels.
    import json

    assert Score.from_dict(json.loads(json.dumps(payload))) == score

    # Stale derived values in a payload are ignored, not trusted: the properties re-derive.
    tampered = dict(
        payload,
        correct_recall=0.9,
        correct_touched=["z"],
        unverified_touched=[],
        overreach_count=99,
    )
    reloaded = Score.from_dict(tampered)
    assert reloaded == score
    assert reloaded.correct_recall == 0.5 and reloaded.overreach_count == 1

    # A row with none of these keys still loads and reads `None`.
    old = Score.from_dict({"touched": ["a"], "expected": ["a"], "gate_ran": True})
    assert old.correct_recall is None and old.correct_touched is None
    assert old.unverified_touched == [] and old.overreach_count == 0
