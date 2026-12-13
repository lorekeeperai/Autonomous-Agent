"""A story started by a schedule or an event states the identity it acts under.

A triggered run carries no caller's credential, so its downstream calls are refused unless the
story names the identity it acts under. The design gate reads each story's own text and
integration points: one that names a schedule / timer / event trigger and no acting identity is
the finding `trigger_identity_unstated` - reported, never a halt, and no new field. Synthetic
names only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.contracts import IntegrationPoint
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready
from tests.unit.test_design_gate import _ledger, _state, design, story


def _story(sid: str, description: str, api: str = "a"):  # type: ignore[no-untyped-def]
    return story(sid).model_copy(
        update={
            "description": description,
            "integration_points": [
                IntegrationPoint(service="s", api=api, direction="push", evidence="s@main::m.f")
            ],
        }
    )


@pytest.mark.parametrize(
    "description",
    [
        "A sweep runs every 10 minutes and cancels each unanswered offer through the order route.",
        "Add a `@Scheduled(fixedDelay = 60000)` method that refunds expired holds.",
        "A cron job closes stale records nightly by calling the ledger.",
        "An `@EventListener` on the booking-changed event calls the notice route.",
        "The handler subscribes to the alpha topic and posts each message to the beta route.",
    ],
)
def test_a_triggered_story_without_an_identity_is_a_finding(description: str) -> None:
    findings = left_out.trigger_identity_unstated(design(_story("S-2", description)))
    assert [f.kind for f in findings] == [left_out.TRIGGER_IDENTITY_UNSTATED]
    assert findings[0].text.startswith("S-2 ")
    # It says what to write instead.
    assert "which identity" in findings[0].text


def test_the_trigger_named_only_by_an_integration_point_counts() -> None:
    subject = design(_story("S-3", "Cancels unanswered offers.", api="timer: every 2 hours"))
    assert len(left_out.trigger_identity_unstated(subject)) == 1


@pytest.mark.parametrize(
    "identity",
    [
        "It acts as the service account `sweeper` and sends its token on every call.",
        "The run has no caller, so each call carries the system credential from the config.",
        "Calls are made on behalf of the admin user whose token the job mints at start.",
    ],
)
def test_one_that_states_the_identity_passes(identity: str) -> None:
    text = f"A sweep runs every 10 minutes and cancels each unanswered offer. {identity}"
    assert left_out.trigger_identity_unstated(design(_story("S-2", text))) == []


def test_stories_without_such_a_trigger_are_untouched() -> None:
    subject = design(
        story("S-1"),
        _story("S-2", "Add POST /alpha/offers; the controller validates the body and saves it."),
        _story(
            "S-3", "Show the event schedule of a venue on the page; consumers of the DTO compile."
        ),
    )
    assert left_out.trigger_identity_unstated(subject) == []


async def test_the_gate_reports_it_and_does_not_refuse(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    subject = design(story("S-1"), _story("S-2", "A cron job closes stale records nightly."))
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.TRIGGER_IDENTITY_UNSTATED] == 1
    assert [
        f for f in led[DELIVERY_KEY]["findings"] if f.startswith(left_out.TRIGGER_IDENTITY_UNSTATED)
    ]


def test_the_architect_is_told_to_state_it() -> None:
    prompt = Path(left_out.__file__).parents[1] / "grounding/prompts/architect_design.md"
    text = " ".join(prompt.read_text("utf-8").split())
    assert "started by a schedule or an event" in text and "identity it acts under" in text
