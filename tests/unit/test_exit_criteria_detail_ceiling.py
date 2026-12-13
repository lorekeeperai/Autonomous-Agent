"""End-to-end test of the 64,000-token detail ceiling.

The detail ceiling (`DEFAULT_SEGMENT_MAX_TOKENS`) is 64,000: an accepted three-story Architect detail
batch measures between 21,000 and 64,000 tokens, so a lower ceiling costs an extra batch call. The clamp
to the role's own ceiling applies, so a default 32,000 role reads 32,000 and an 80,000 role 64,000; the
read-timeout floor follows through `thinking_read_timeout_floor` (1,187 s at 64,000); the re-ask under
the 80,000 sketch ceiling is the backstop where the sketch ceiling is above the batch ceiling.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from strands.types.exceptions import MaxTokensReachedException

from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DEFAULT_SKETCH_MAX_TOKENS,
    thinking_read_timeout_floor,
)
from autonomous_agent.contracts import Design
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SEGMENT_DONE,
    SEGMENT_FAILED,
    SEGMENT_RETRIED,
    author_in_segments,
)
from tests.unit.test_segment_ceiling_scope import STUB_CEILING, _settings
from tests.unit.test_segment_retry import CUT, _led
from tests.unit.test_segments import (
    StubAgent,
    _Call,
    _segment_events,
    _story_details,
    design_sketch,
)

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")
#: A large three-story detail batch, and the one token past the ceiling.
LARGEST_MEASURED_BATCH = 63_441
ONE_OVER = DEFAULT_SEGMENT_MAX_TOKENS + 1


class SizedAgent(StubAgent):
    """A stub whose answers have a **size**: a call whose live ceiling is below what its answer needs is
    cut, the way the SDK reports it (`MaxTokensReachedException`, the partial turn left in the history,
    the whole ceiling spent, no answer consumed - so the same answer serves the re-ask)."""

    def __init__(self, answers: list[Any], *, needs: dict[int, int]) -> None:
        super().__init__(answers)
        self.needs = dict(needs)

    async def invoke_async(
        self,
        prompt: Any = None,
        *,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        number = len(self.calls) + 1
        ceiling = self.model.config.get("max_tokens")
        need = self.needs.get(number)
        if need is not None and isinstance(ceiling, int) and need > ceiling:
            self.calls.append(_Call(prompt, list(self.messages), structured_output_model, ceiling))
            self.messages.append({"role": "user", "content": [{"text": str(prompt)}]})
            self.messages.append({"role": "assistant", "content": [{"text": "partial"}]})
            usage = self.event_loop_metrics.accumulated_usage
            usage["inputTokens"] += 1_000
            usage["outputTokens"] += ceiling
            usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
            raise MaxTokensReachedException(CUT)
        return await super().invoke_async(
            prompt,
            invocation_state=invocation_state,
            structured_output_model=structured_output_model,
            **kwargs,
        )


def _sized(needs: dict[int, int]) -> SizedAgent:
    """Two skeletons, two single-story detail batches (`size=1`); `needs` is call number → tokens."""
    return SizedAgent(
        [design_sketch("S1", "S2"), _story_details("S1"), _story_details("S2")], needs=needs
    )


async def test_a_batch_that_fits_the_new_ceiling_is_not_re_asked(tmp_path: Path) -> None:
    """Under an 80,000 role a detail batch of exactly 64,000 tokens is answered on the first ask."""
    settings = _settings(tmp_path / "raised", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    agent = _sized({2: DEFAULT_SEGMENT_MAX_TOKENS})
    led = _led(tmp_path, "led-fits")
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert isinstance(design, Design)
    assert [s.id for s in design.stories] == ["S1", "S2"]
    assert [c.max_tokens for c in agent.calls] == [80_000, 64_000, 64_000], "no re-ask"
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_DONE, SEGMENT_DONE]
    assert agent.model.config["max_tokens"] == STUB_CEILING, "restored after each"


async def test_a_batch_one_token_over_is_cut_and_re_asked_once(tmp_path: Path) -> None:
    """64,001 tokens is cut under 64,000 and re-asked once under the 80,000 sketch ceiling."""
    settings = _settings(tmp_path / "raised", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    agent = _sized({2: ONE_OVER, 3: ONE_OVER})
    led = _led(tmp_path, "led-over")
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert [s.id for s in design.stories] == ["S1", "S2"], "assembled complete"
    assert [c.max_tokens for c in agent.calls] == [
        80_000,
        64_000,
        80_000,
        64_000,
    ], "sketch, the cut batch, the re-ask under the sketch ceiling, the next batch"
    assert agent.calls[2].history == [], "the re-ask starts a fresh conversation"
    events = _segment_events(led)
    assert [(e["phase"], e["segment"]) for e in events] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_DONE, 1),
        (SEGMENT_DONE, 2),
    ]
    assert events[0]["ceiling"] == 64_000 and events[0]["retry_ceiling"] == 80_000
    assert agent.model.config["max_tokens"] == STUB_CEILING, "restored after each"


async def test_exit_criteria_detail_ceiling(tmp_path: Path) -> None:
    # --- 1. the constant and its floor, computed by the function ------------------------------------------
    assert DEFAULT_SEGMENT_MAX_TOKENS == 64_000, "criterion 1: the detail ceiling is 64,000"
    assert DEFAULT_SEGMENT_MAX_TOKENS > LARGEST_MEASURED_BATCH, "above every measured batch"
    assert DEFAULT_SKETCH_MAX_TOKENS > DEFAULT_SEGMENT_MAX_TOKENS, "the re-ask keeps its headroom"
    assert (
        thinking_read_timeout_floor(DEFAULT_SEGMENT_MAX_TOKENS) == 1_187
    ), "criterion 1: the floor"
    assert [thinking_read_timeout_floor(n) for n in (16_000, 32_000, 80_000)] == [387, 654, 1_454]

    # --- 2. the clamp table: what each role ceiling reads -----------------------------------------------------
    default = _settings(tmp_path / "default")
    raised = _settings(tmp_path / "raised", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    wide = _settings(tmp_path / "wide", AA_MAX_TOKENS_ARCHITECT_DESIGN="128000")
    assert default.model_for("architect_design").max_tokens == DEFAULT_MAX_TOKENS == 32_000
    table = {
        name: (
            s.segment_response_tokens("architect_design"),
            s.segment_model("architect_design").read_timeout,
            s.sketch_response_tokens("architect_design"),
        )
        for name, s in (("default", default), ("raised", raised), ("wide", wide))
    }
    assert table == {
        "default": (32_000, 654, 32_000),
        "raised": (64_000, 1_187, 80_000),
        "wide": (64_000, 1_187, 80_000),
    }, "criterion 2: the clamp to the role's own ceiling is unchanged"
    # the default role is built unchanged; the raised role keeps its own 1,454 s at construction (the
    # sketch is its largest call) and its detail calls read the 1,187 s floor
    assert default.built_model("architect_design") == default.model_for("architect_design")
    assert raised.built_model("architect_design").read_timeout == 1_454

    # --- 3. the boundary: 64,000 fits, 64,001 is cut and re-asked once ------------------------------------------
    # distinct ledger names inside the two helpers, so one `tmp_path` serves both
    await test_a_batch_that_fits_the_new_ceiling_is_not_re_asked(tmp_path)
    await test_a_batch_one_token_over_is_cut_and_re_asked_once(tmp_path)

    # --- 4. a role capped at the batch ceiling has no re-ask: sketch and batch coincide ------------------------
    capped = _settings(tmp_path / "capped", AA_MAX_TOKENS_ARCHITECT_DESIGN="64000")
    assert capped.sketch_response_tokens("architect_design") == capped.segment_response_tokens(
        "architect_design"
    )
    agent = _sized({2: ONE_OVER, 3: ONE_OVER})
    led = _led(tmp_path, "led-capped")
    with pytest.raises(MaxTokensReachedException):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=capped
        )
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_FAILED], "criterion 4: no retry"
    assert len(agent.calls) == 2
    assert agent.model.config["max_tokens"] == STUB_CEILING
    # and so does the default role, whose 32,000 clamps both ceilings to the same figure
    assert default.sketch_response_tokens("architect_design") == default.segment_response_tokens(
        "architect_design"
    )

    # --- 5. the documents -----------------------------------------------------------------------------------------
    for name in OPERATOR_DOCS:
        if name == "docs/operator-guide.md":
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "64,000" in text, f"criterion 5: {name} states the ceiling"
        assert re.search(r"1,187\s*s", text), f"criterion 5: {name} states the floor"
