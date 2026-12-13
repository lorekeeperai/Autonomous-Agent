"""The acting-identity check fires on the story that runs a scheduled or event-started job, not on
one that only mentions another story's job.

A story saying "left for the sweep" or "S-4's sweep pays it" only mentions a trigger. The check
asks whether the story *runs* the trigger: it declares the mechanism, or it names the job in what
it writes (title, `emits`, `writes_under`, an integration point), or its description introduces
the job. A job referred to, or attributed to another story, is a mention. Synthetic names only.
"""

from __future__ import annotations

import pytest

from autonomous_agent.nodes import left_out
from tests.unit.test_design_gate import design, story


def _story(sid: str, description: str, **update: object):  # type: ignore[no-untyped-def]
    return story(sid).model_copy(update={"description": description, **update})


RUNS_IT = _story(
    "S-4",
    "Create `jobs/sweep.js` exporting `sweep(now)`; a cron expression from the config starts it.",
    title="Offer sweep handler",
    emits=["sweep(now)"],
    writes_under=["alpha/src/jobs/sweep.js"],
)
RUNS_IT_AND_SAYS_WHO = RUNS_IT.model_copy(
    update={
        "description": RUNS_IT.description
        + " The sweep has no caller: every call carries the service-account token."
    }
)


@pytest.mark.parametrize(
    "mention",
    [
        "Answer an offer: an overdue offer is refused and left `requested` for the sweep.",
        "A payout failure keeps status 1 and says so in `msg` (S-4's sweep pays it).",
        "The row is picked up later by the nightly job of S-4.",
        "Rows are left for S-4's cron handler; this story adds the column only.",
    ],
)
def test_a_story_that_only_mentions_the_job_is_not_flagged(mention: str) -> None:
    subject = design(RUNS_IT, _story("S-9", mention))
    assert [f.text.split(" ")[0] for f in left_out.trigger_identity_unstated(subject)] == ["S-4"]


def test_the_story_that_runs_the_job_and_states_no_identity_is_flagged() -> None:
    findings = left_out.trigger_identity_unstated(design(RUNS_IT))
    assert [f.kind for f in findings] == [left_out.TRIGGER_IDENTITY_UNSTATED]
    assert findings[0].text.startswith("S-4 ")


def test_the_story_that_runs_the_job_and_states_its_identity_is_not() -> None:
    subject = design(RUNS_IT_AND_SAYS_WHO, _story("S-9", "Left for the sweep of S-4."))
    assert left_out.trigger_identity_unstated(subject) == []


@pytest.mark.parametrize(
    "update",
    [
        {"title": "Settlement sweep"},
        {"emits": ["settlement.sweep.delay-ms"]},
        {"writes_under": ["alpha/src/main/sweep/"]},
    ],
)
def test_a_job_named_in_what_the_story_writes_is_the_story_s_own(update: dict[str, object]) -> None:
    subject = design(_story("S-2", "Pays each settled departure.", **update))
    assert len(left_out.trigger_identity_unstated(subject)) == 1


@pytest.mark.parametrize(
    "description",
    [
        "Add a nightly job that expires the holds.",
        "New `sweep/Settlement` component pays each settled departure.",
        "Registers a timer which closes stale records.",
        "Exports the model. `sweep(now)` walks the pending rows and lapses each overdue one.",
    ],
)
def test_a_job_the_description_introduces_is_the_story_s_own(description: str) -> None:
    assert len(left_out.trigger_identity_unstated(design(_story("S-2", description)))) == 1


def test_runs_trigger_says_which_words_it_read() -> None:
    assert left_out.runs_trigger(RUNS_IT) is not None
    assert left_out.runs_trigger(_story("S-9", "Left for the sweep."), ["S-4"]) is None
    # Total on a shape it does not know.
    assert left_out.runs_trigger(object()) is None
