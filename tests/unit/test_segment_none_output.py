"""Segment None-output re-ask.

A detail batch can return a result whose `structured_output` is `None` — no `StructuredOutputException`
(the SDK raises it only on a *second* `end_turn`), no `MaxTokensReachedException`. A result without its
output model is the third shape of the one-retry branch: re-asked once in a fresh conversation at the
batch ceiling, recorded `retried`; a second miss fails.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.contracts import Design
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SEGMENT_DONE,
    SEGMENT_FAILED,
    SEGMENT_RETRIED,
    MissingStructuredOutput,
    author_in_segments,
)
from tests.unit.test_segment_ceiling_scope import STUB_CEILING, _settings
from tests.unit.test_segment_retry import _led
from tests.unit.test_segments import (
    StubAgent,
    _Call,
    _segment_events,
    _story_details,
    design_sketch,
)

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")
#: The SDK's forced-mode nudge, the user text that follows the orphaned tool_use.
NUDGE = "You must format the previous response as structured output."


class NoneAgent(StubAgent):
    """A stub whose configured calls return normally with no output model.

    The call is recorded, the turns land in the history the way the SDK left them (an orphaned tool_use,
    then the nudge), the spend counts a small answer, and the result carries `structured_output=None` —
    or, with `wrong`, another model's instance — without consuming an answer, so the same answer serves
    the re-ask.
    """

    def __init__(self, answers: list[Any], *, none_on: set[int], wrong: Any = None) -> None:
        super().__init__(answers)
        self.none_on = set(none_on)
        self.wrong = wrong

    async def invoke_async(
        self,
        prompt: Any = None,
        *,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        if len(self.calls) + 1 in self.none_on:
            self.calls.append(
                _Call(
                    prompt,
                    list(self.messages),
                    structured_output_model,
                    self.model.config.get("max_tokens"),
                )
            )
            self.messages.append({"role": "user", "content": [{"text": str(prompt)}]})
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "tooluse_orphan",
                                "name": "shared_write",
                                "input": {},
                            }
                        }
                    ],
                }
            )
            self.messages.append({"role": "user", "content": [{"text": NUDGE}]})
            usage = self.event_loop_metrics.accumulated_usage
            usage["inputTokens"] += 1_000
            usage["outputTokens"] += 500
            usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
            return SimpleNamespace(structured_output=self.wrong)
        return await super().invoke_async(
            prompt,
            invocation_state=invocation_state,
            structured_output_model=structured_output_model,
            **kwargs,
        )


def _none_agent(none_on: set[int], wrong: Any = None) -> NoneAgent:
    return NoneAgent(
        [design_sketch("S1", "S2"), _story_details("S1"), _story_details("S2")],
        none_on=none_on,
        wrong=wrong,
    )


async def test_a_detail_call_without_its_output_model_is_re_asked_once(tmp_path: Path) -> None:
    """One `None` result → one fresh ask at the same batch ceiling, `retried` then `exit`."""
    # A raised role, so the sketch (80,000) and the batch (64,000) ceilings differ in the list
    settings = _settings(tmp_path / "once", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    agent = _none_agent({2})
    led = _led(tmp_path, "led-once")
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert isinstance(design, Design)
    assert [s.id for s in design.stories] == ["S1", "S2"], "assembled complete"
    assert [c.max_tokens for c in agent.calls] == [
        80_000,
        64_000,
        64_000,
        64_000,
    ], "sketch, the empty batch, the re-ask at the same batch ceiling, next batch"
    assert agent.calls[2].history == [], "the re-ask starts a fresh conversation"
    assert agent.model.config["max_tokens"] == STUB_CEILING, "restored after each"
    events = _segment_events(led)
    assert [(e["phase"], e["segment"]) for e in events] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_DONE, 1),
        (SEGMENT_DONE, 2),
    ]
    retried = events[0]
    assert retried["items"] == ["S1"] and retried["of"] == 2
    assert "MissingStructuredOutput" in retried["why"] and "NoneType" in retried["why"]
    assert "StoryDetails" in retried["why"], "the model that was asked for is named"
    assert (
        "ceiling" not in retried and "retry_ceiling" not in retried
    ), "no ceilings: nothing was cut"
    assert retried["output_tokens"] >= 500, "the empty call's spend is kept"


async def test_a_second_miss_fails_and_propagates_as_a_value_error(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "twice")
    agent = _none_agent({2, 3})
    led = _led(tmp_path, "led-twice")
    with pytest.raises(MissingStructuredOutput) as info:
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert isinstance(info.value, ValueError), "the old readers keep their type"
    assert str(info.value) == (
        "the segment returned no StoryDetails; the result carried NoneType instead"
    ), "the old words"
    assert [(e["phase"], e["segment"]) for e in _segment_events(led)] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_FAILED, 1),
    ]
    assert len(agent.calls) == 3, "sketch, the miss, the re-ask - and no third ask"
    assert agent.model.config["max_tokens"] == STUB_CEILING


async def test_a_result_carrying_the_wrong_model_is_the_same_shape(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "wrong")
    agent = _none_agent({2}, wrong=design_sketch("S1", "S2"))
    led = _led(tmp_path, "led-wrong")
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert [s.id for s in design.stories] == ["S1", "S2"]
    events = _segment_events(led)
    assert [e["phase"] for e in events] == [SEGMENT_RETRIED, SEGMENT_DONE, SEGMENT_DONE]
    assert "DesignSketch" in events[0]["why"], "the type that came back is named"


async def test_the_sketch_call_is_not_re_asked(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "sketch")
    agent = _none_agent({1})
    led = _led(tmp_path, "led-sketch")
    with pytest.raises(MissingStructuredOutput, match="returned no DesignSketch"):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert _segment_events(led) == [], "no segment event: the sketch is not a segment"
    assert len(agent.calls) == 1, "no second ask"


async def test_exit_criteria_segment_none_output_re_ask(tmp_path: Path) -> None:
    # --- 1. once: re-asked once, fresh conversation, batch ceiling, one `retried` before `exit`, complete ------
    # A raised role, so the sketch (80,000) and the batch (64,000) ceilings differ in the list
    settings = _settings(tmp_path / "c1", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    agent = _none_agent({2})
    led = _led(tmp_path, "led-c1")
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert [s.id for s in design.stories] == ["S1", "S2"], "criterion 1: complete"
    assert [c.max_tokens for c in agent.calls] == [80_000, 64_000, 64_000, 64_000], "criterion 1"
    assert agent.calls[2].history == [], "criterion 1: fresh conversation"
    assert agent.model.config["max_tokens"] == STUB_CEILING, "criterion 1: ceiling restored"
    events = _segment_events(led)
    assert [(e["phase"], e["segment"]) for e in events] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_DONE, 1),
        (SEGMENT_DONE, 2),
    ], "criterion 1: the record"
    retried = events[0]
    assert retried["items"] == ["S1"] and retried["of"] == 2
    assert "MissingStructuredOutput" in retried["why"] and "NoneType" in retried["why"]
    assert "ceiling" not in retried and "retry_ceiling" not in retried

    # --- 2. twice: `retried`, `failed`, the exception propagates and is a ValueError ---------------------------
    agent = _none_agent({2, 3})
    led = _led(tmp_path, "led-c2")
    with pytest.raises(MissingStructuredOutput) as info:
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert isinstance(info.value, ValueError), "criterion 2"
    assert [(e["phase"], e["segment"]) for e in _segment_events(led)] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_FAILED, 1),
    ], "criterion 2"
    assert "MissingStructuredOutput" in _segment_events(led)[1]["why"]

    # --- 3. the wrong model is the same shape ----------------------------------------------------------------
    agent = _none_agent({2}, wrong=design_sketch("S1", "S2"))
    led = _led(tmp_path, "led-c3")
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings)
    events = _segment_events(led)
    assert [e["phase"] for e in events] == [
        SEGMENT_RETRIED,
        SEGMENT_DONE,
        SEGMENT_DONE,
    ], "criterion 3"
    assert "DesignSketch" in events[0]["why"], "criterion 3: names the type"

    # --- 4. the sketch is not re-asked ------------------------------------------------------------------------
    agent = _none_agent({1})
    led = _led(tmp_path, "led-c4")
    with pytest.raises(MissingStructuredOutput):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert _segment_events(led) == [] and len(agent.calls) == 1, "criterion 4"

    # --- 5. any other exception still fails without a retry -----------------------------------------------
    other = StubAgent(
        [design_sketch("S1", "S2"), _story_details("S1"), _story_details("S2")], fails_on=2
    )
    led = _led(tmp_path, "led-c5")
    with pytest.raises(RuntimeError):
        await author_in_segments(
            other, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_FAILED], "criterion 5"
    assert len(other.calls) == 2

    # --- 6. the documents ---------------------------------------------------------------------------------------
    for name in DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "MissingStructuredOutput" in text, f"criterion 6: {name} names the exception"
