"""The sketch ceiling covers the artifact.

`max_tokens` bounds thinking plus response text together and nothing bounds the thinking from above, so a
sketch's size is thinking-dominated. The ceiling is 80,000, and the clamp to the role's own ceiling keeps a
default-configured role at 32,000.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DEFAULT_SKETCH_MAX_TOKENS,
    thinking_read_timeout_floor,
)
from autonomous_agent.nodes.segments import DESIGN_SEGMENTS, author_in_segments
from tests.unit.test_segment_ceiling_scope import STUB_CEILING, _design_agent, _settings

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")


async def test_exit_criteria_sketch_ceiling_artifact(tmp_path: Path) -> None:
    # --- 1. the constant and its floor ------------------------------------------------------------------------
    assert DEFAULT_SKETCH_MAX_TOKENS == 80_000, "criterion 1: the sketch ceiling is 80,000"
    assert thinking_read_timeout_floor(DEFAULT_SKETCH_MAX_TOKENS) == 1_454
    assert DEFAULT_SKETCH_MAX_TOKENS > 32_000, "the figure the estate-wide sketch was cut at"

    # --- 2. the clamp: what each role ceiling sketches under, and what it is built with ------------------------
    default = _settings(tmp_path / "default")
    assert default.model_for("architect_design").max_tokens == DEFAULT_MAX_TOKENS == 32_000
    assert (
        default.sketch_response_tokens("architect_design") == 32_000
    ), "criterion 2: the default clamps"
    assert default.built_model("architect_design") == default.model_for("architect_design")
    raised = _settings(tmp_path / "raised", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    assert (
        raised.sketch_response_tokens("architect_design") == 80_000
    ), "criterion 2: 80,000 sketches under 80,000"
    assert raised.built_model("architect_design") == raised.model_for(
        "architect_design"
    ), "criterion 2: the sketch is the role's own ceiling, so the role is built unchanged (AA-181 lowered it)"
    assert raised.built_model("architect_design").read_timeout == 1_454
    wide = _settings(tmp_path / "wide", AA_MAX_TOKENS_ARCHITECT_DESIGN="128000")
    assert (
        wide.sketch_response_tokens("architect_design") == 80_000
    ), "criterion 2: 128,000 sketches under 80,000"
    assert (
        wide.model_for("architect_design").read_timeout
        == thinking_read_timeout_floor(128_000)
        == 2_254
    )
    assert (
        wide.built_model("architect_design").read_timeout == 1_454
    ), "criterion 2: lowered to the sketch floor"

    # --- 3. detail calls are untouched --------------------------------------------------------------------------
    # The detail ceiling is 64,000 and the role's own ceiling clamps it - 32,000 / 654 s at
    # the default, 64,000 / 1,187 s at 80,000 and at 128,000
    for settings, detail, floor in (
        (default, 32_000, 654),
        (raised, 64_000, 1_187),
        (wide, 64_000, 1_187),
    ):
        assert settings.segment_response_tokens("architect_design") == detail
        assert detail == min(
            settings.model_for("architect_design").max_tokens, DEFAULT_SEGMENT_MAX_TOKENS
        )
        assert (
            settings.segment_model("architect_design").read_timeout == floor
        ), "criterion 3: the detail floor follows the clamp"

    # --- 4. the engine applies the ceiling per call and restores after each ------------------------------------
    agent = _design_agent(batches=2)
    await author_in_segments(agent, DESIGN_SEGMENTS, "input", size=1, settings=raised)
    assert agent.calls[0].max_tokens == 80_000, "criterion 4: the sketch ran under 80,000"
    for call in agent.calls[1:]:
        assert (
            call.max_tokens == 64_000
        ), "criterion 4: detail calls at 64,000 (26/09/2026, AA-243; 16,000 before)"
    assert agent.model.config["max_tokens"] == STUB_CEILING, "criterion 4: restored after each"

    # --- 5. the documents ---------------------------------------------------------------------------------------
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        if name != "docs/operator-guide.md":
            assert "80,000" in text, f"criterion 5: {name} states the ceiling"
