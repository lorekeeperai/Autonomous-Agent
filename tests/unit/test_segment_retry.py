"""A segment cut is retried under the sketch ceiling.

`max_tokens` bounds thinking plus JSON and nothing bounds the thinking, so a detail call can be cut at its
ceiling (`MaxTokensReachedException`). A cut detail call is re-asked once, in a fresh conversation, under
the sketch ceiling, and recorded `retried`; a second cut fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from strands.types.exceptions import MaxTokensReachedException, StructuredOutputException

from autonomous_agent.config import DEFAULT_SEGMENT_MAX_TOKENS
from autonomous_agent.contracts import Design
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SEGMENT_DONE,
    SEGMENT_FAILED,
    SEGMENT_RETRIED,
    author_in_segments,
)
from tests.unit.test_segment_ceiling_scope import STUB_CEILING, _settings
from tests.unit.test_segments import (
    StubAgent,
    _Call,
    _ledger,
    _segment_events,
    _story_details,
    design_sketch,
)

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")
CUT = "Model stopped generating due to maximum token limit."


class CutAgent(StubAgent):
    """A stub whose configured calls are cut at the ceiling, the way the SDK reports it.

    The call is recorded with the live ceiling, a partial turn lands in the history (the SDK appends the
    partial message), the spend counts the whole ceiling, and `MaxTokensReachedException` is raised
    without consuming an answer - so the same answer serves the retry.
    """

    def __init__(self, answers: list[Any], *, cut_on: set[int]) -> None:
        super().__init__(answers)
        self.cut_on = set(cut_on)

    async def invoke_async(
        self,
        prompt: Any = None,
        *,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        if len(self.calls) + 1 in self.cut_on:
            self.calls.append(
                _Call(
                    prompt,
                    list(self.messages),
                    structured_output_model,
                    self.model.config.get("max_tokens"),
                )
            )
            self.messages.append({"role": "user", "content": [{"text": str(prompt)}]})
            self.messages.append({"role": "assistant", "content": [{"text": "partial"}]})
            usage = self.event_loop_metrics.accumulated_usage
            usage["inputTokens"] += 1_000
            usage["outputTokens"] += DEFAULT_SEGMENT_MAX_TOKENS
            usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
            raise MaxTokensReachedException(CUT)
        return await super().invoke_async(
            prompt,
            invocation_state=invocation_state,
            structured_output_model=structured_output_model,
            **kwargs,
        )


def _agent(cut_on: set[int]) -> CutAgent:
    return CutAgent(
        [design_sketch("S1", "S2"), _story_details("S1"), _story_details("S2")], cut_on=cut_on
    )


def _led(tmp_path: Path, name: str) -> Any:
    d = tmp_path / name
    d.mkdir()
    led, _ = _ledger(d)
    return led


async def test_exit_criteria_segment_retry(tmp_path: Path) -> None:
    # --- 1. cut once: re-asked once under the sketch ceiling, fresh conversation, assembled complete -----------
    # The detail ceiling is 64,000, so a default 32,000 role's sketch and batch ceilings
    # coincide and it has no re-ask (criterion 4 below); the headroom cases are the roles above 64,000
    for name, extra, retry in (
        ("raised", {"AA_MAX_TOKENS_ARCHITECT_DESIGN": "80000"}, 80_000),
        ("wide", {"AA_MAX_TOKENS_ARCHITECT_DESIGN": "128000"}, 80_000),
    ):
        settings = _settings(tmp_path / name, **extra)
        assert settings.sketch_response_tokens("architect_design") == retry
        agent = _agent({2})
        led = _led(tmp_path, f"led-{name}")
        design = await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
        assert isinstance(design, Design)
        assert [s.id for s in design.stories] == ["S1", "S2"], "criterion 1: assembled complete"
        assert [c.max_tokens for c in agent.calls] == [
            retry,
            64_000,
            retry,
            64_000,
        ], f"criterion 1 ({name}): sketch, cut batch, retry under the sketch ceiling, next batch"
        assert agent.calls[2].history == [], "criterion 1: the retry starts a fresh conversation"
        assert agent.model.config["max_tokens"] == STUB_CEILING, "criterion 1: restored after each"
        # --- 2. the record: one `retried` event before that batch's `exit` --------------------------------------
        events = _segment_events(led)
        assert [(e["phase"], e["segment"]) for e in events] == [
            (SEGMENT_RETRIED, 1),
            (SEGMENT_DONE, 1),
            (SEGMENT_DONE, 2),
        ], f"criterion 2 ({name})"
        retried = events[0]
        assert retried["items"] == ["S1"] and retried["of"] == 2
        assert retried["ceiling"] == DEFAULT_SEGMENT_MAX_TOKENS == 64_000
        assert retried["retry_ceiling"] == retry
        assert "MaxTokensReachedException" in retried["why"]
        assert (
            retried["output_tokens"] >= DEFAULT_SEGMENT_MAX_TOKENS
        ), "the cut call's spend is kept"

    # --- 3. cut twice: `retried` then `failed`, the exception propagates, the ceiling is restored -------------
    settings = _settings(tmp_path / "twice", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    agent = _agent({2, 3})
    led = _led(tmp_path, "led-twice")
    with pytest.raises(MaxTokensReachedException):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert [(e["phase"], e["segment"]) for e in _segment_events(led)] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_FAILED, 1),
    ], "criterion 3: one retry, then the failure"
    assert [c.max_tokens for c in agent.calls] == [80_000, 64_000, 80_000]
    assert agent.model.config["max_tokens"] == STUB_CEILING

    # --- 4. no headroom - a role at the segment ceiling, or no settings - means no retry ----------------------
    low = _settings(
        tmp_path / "low", AA_MAX_TOKENS_ARCHITECT_DESIGN=str(DEFAULT_SEGMENT_MAX_TOKENS)
    )
    assert low.sketch_response_tokens("architect_design") == low.segment_response_tokens(
        "architect_design"
    )
    agent = _agent({2})
    led = _led(tmp_path, "led-low")
    with pytest.raises(MaxTokensReachedException):
        await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=low)
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_FAILED], "criterion 4: no retry"
    assert len(agent.calls) == 2
    # The default 32,000 role is such a role - both ceilings clamp to its own 32,000
    default = _settings(tmp_path / "default")
    assert (
        default.sketch_response_tokens("architect_design")
        == default.segment_response_tokens("architect_design")
        == 32_000
    )
    agent = _agent({2})
    led = _led(tmp_path, "led-default")
    with pytest.raises(MaxTokensReachedException):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=default
        )
    assert [e["phase"] for e in _segment_events(led)] == [
        SEGMENT_FAILED
    ], "criterion 4: the default"
    agent = _agent({2})
    led = _led(tmp_path, "led-none")
    with pytest.raises(MaxTokensReachedException):
        await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert [e["phase"] for e in _segment_events(led)] == [
        SEGMENT_FAILED
    ], "criterion 4: no settings"

    # --- 5. any other exception still fails without a retry --------------------------------------------------
    other = StubAgent(
        [design_sketch("S1", "S2"), _story_details("S1"), _story_details("S2")], fails_on=2
    )
    led = _led(tmp_path, "led-other")
    with pytest.raises(RuntimeError):
        await author_in_segments(
            other, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_FAILED], "criterion 5"
    assert len(other.calls) == 2

    # --- 6. the documents ---------------------------------------------------------------------------------------
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "`retried`" in text, f"criterion 6: {name} lists the phase"


# --- a detail call that ends without its output tool -------------------------------------------------------

#: The SDK's message when the forced re-ask also ended the turn (`event_loop.py:367`).
NO_TOOL = "The model failed to invoke the structured output tool even after it was forced."


class ProseAgent(StubAgent):
    """A stub whose configured calls answer in prose: the SDK's forced re-ask fails and it raises.

    The call is recorded, both turns land in the history (the SDK appended the prose answer and its
    nudge), the spend counts a small answer, and `StructuredOutputException` is raised without consuming
    an answer - so the same answer serves the retry.
    """

    def __init__(self, answers: list[Any], *, prose_on: set[int]) -> None:
        super().__init__(answers)
        self.prose_on = set(prose_on)

    async def invoke_async(
        self,
        prompt: Any = None,
        *,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        if len(self.calls) + 1 in self.prose_on:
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
                {"role": "assistant", "content": [{"text": "here is the story..."}]}
            )
            usage = self.event_loop_metrics.accumulated_usage
            usage["inputTokens"] += 1_000
            usage["outputTokens"] += 400
            usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
            raise StructuredOutputException(NO_TOOL)
        return await super().invoke_async(
            prompt,
            invocation_state=invocation_state,
            structured_output_model=structured_output_model,
            **kwargs,
        )


def _prose_agent(prose_on: set[int]) -> ProseAgent:
    return ProseAgent(
        [design_sketch("S1", "S2"), _story_details("S1"), _story_details("S2")], prose_on=prose_on
    )


async def test_a_detail_call_without_its_output_tool_is_re_asked_once(tmp_path: Path) -> None:
    """Without a forcing `tool_choice` (`roles/model.py`), a detail call
    that still answers in prose surfaces as `StructuredOutputException`; one fresh ask, recorded."""
    # A raised role, so the sketch (80,000) and the batch (64,000) ceilings differ in the list
    settings = _settings(tmp_path / "once", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    agent = _prose_agent({2})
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
    ], "sketch, the prose batch, the re-ask at the same batch ceiling, next batch"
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
    assert (
        "StructuredOutputException" in retried["why"]
        and "even after it was forced" in retried["why"]
    )
    assert (
        "ceiling" not in retried and "retry_ceiling" not in retried
    ), "no ceilings: nothing was cut"

    # twice: `retried`, then `failed`, and the exception propagates - a run halts
    agent = _prose_agent({2, 3})
    led = _led(tmp_path, "led-twice")
    with pytest.raises(StructuredOutputException):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert [(e["phase"], e["segment"]) for e in _segment_events(led)] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_FAILED, 1),
    ]
    assert agent.model.config["max_tokens"] == STUB_CEILING
