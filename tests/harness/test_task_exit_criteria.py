"""``ExpectedArtifacts``, ``Task.expected_artifacts`` and ``tasks.exit_criteria``.

A task's exit criteria live once, in the prompt's closing ``Done when:`` clause; ``exit_criteria``
reads them back the way the hand-written ``exit-criteria-<environment>.md`` files split them (on
``;``, one criterion per row). The expected artifacts are a structured field because a consumer reads
it: a close-out helper compares each arm's changed files
against it. The field is the last of ``Task`` so every registered literal parses unchanged.
"""

from __future__ import annotations

import dataclasses

import pytest

from autonomous_agent.harness.task import DONE_WHEN, ExpectedArtifacts, Task, exit_criteria


def _task(prompt: str, **overrides: object) -> Task:
    fields: dict[str, object] = {
        "id": "synthetic-task",
        "title": "synthetic",
        "prompt": prompt,
        "hypothesis": "Prediction. Blast radius. Falsification.",
    }
    fields.update(overrides)
    return Task(**fields)  # type: ignore[arg-type]


def test_exit_criteria_splits_the_done_when_clause() -> None:
    assert DONE_WHEN == "Done when:"
    task = _task("The payer is told how long a price holds.\n\nDone when: one holds; two is said.")
    assert task.prompt.count(DONE_WHEN) == 1
    assert exit_criteria(task) == ("one holds", "two is said")


def test_exit_criteria_is_empty_without_the_clause() -> None:
    assert exit_criteria(_task("No clause at all.")) == ()


def test_exit_criteria_uses_the_last_clause_and_drops_blanks() -> None:
    prompt = (
        "Done when: the first clause is a quotation; it is not the one measured.\n\n"
        "The real text.\n\nDone when:  one ; two.;  ; three. "
    )
    assert exit_criteria(_task(prompt)) == ("one", "two", "three")
    # Only one trailing full stop is removed; an inner one stays.
    assert exit_criteria(_task("Done when: a. b.")) == ("a. b",)
    # A clause with nothing after it is empty.
    assert exit_criteria(_task("Done when:")) == ()
    assert exit_criteria(_task("Done when: ; . ;")) == ()


def test_expected_artifacts_field_defaults_empty_and_round_trips() -> None:
    assert _task("x").expected_artifacts == ()

    artifacts = (
        ExpectedArtifacts(
            directory="ts-inside-payment-service",
            sources=("src/main/java/inside_payment/service/*.java",),
            tests=("src/test/java/inside_payment/service/*Test.java",),
            interfaces=("src/main/java/inside_payment/controller/*.java",),
        ),
        ExpectedArtifacts(
            directory="ts-payment-service",
            sources=("src/main/java/com/trainticket/service/*.java",),
            tests=("src/test/java/com/trainticket/service/*Test.java",),
        ),
    )
    task = _task("Done when: a; b.", expected_artifacts=artifacts)
    assert task.expected_artifacts == artifacts
    assert task.expected_artifacts[1].interfaces == ()
    assert task.expected_artifacts[0].directory == "ts-inside-payment-service"

    # Frozen and hashable, like ``Task`` itself.
    assert dataclasses.is_dataclass(ExpectedArtifacts)
    assert len({*artifacts}) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        artifacts[0].directory = "other"  # type: ignore[misc]
    assert [f.name for f in dataclasses.fields(ExpectedArtifacts)] == [
        "directory",
        "sources",
        "tests",
        "interfaces",
    ]
    assert dataclasses.fields(Task)[-1].name == "expected_artifacts"
