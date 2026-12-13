"""The sketch ceiling.

The sketch call is the artifact minus its items — every skeleton plus the whole blast radius — so it grows
with the design and the research, not with `segment_batch`. The sketch runs under its own ceiling,
`DEFAULT_SKETCH_MAX_TOKENS` (80,000 - the pins below read the *effective* ceiling,
`sketch_response_tokens`, which the role's own 32,000 default clamps), and the read-timeout floor follows
it; the detail calls keep the batch ceiling.
"""

from __future__ import annotations

import re
from pathlib import Path

from autonomous_agent import config
from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DEFAULT_SKETCH_MAX_TOKENS,
    Settings,
    thinking_read_timeout_floor,
)
from autonomous_agent.nodes.segments import DESIGN_SEGMENTS, PLAN_SEGMENTS, author_in_segments
from tests.unit.test_segment_ceiling_scope import _design_agent, _plan_agent, _settings

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md")


async def test_exit_criteria_sketch_ceiling(tmp_path: Path) -> None:
    # --- 1. the constant and the clamp ----------------------------------------------------------------------
    # 80,000 - see test_sketch_ceiling_artifact.py
    assert DEFAULT_SKETCH_MAX_TOKENS == 80_000, "criterion 1: the sketch ceiling is 80,000"
    # the claim is the headroom, so > 64,000
    assert DEFAULT_SKETCH_MAX_TOKENS > DEFAULT_SEGMENT_MAX_TOKENS
    plan_only = _settings(tmp_path / "plan", AA_IMPLEMENT_CODE="0")
    # the default role's own 32,000 clamps the constant, so a default-configured role sketches under 32,000
    assert plan_only.sketch_response_tokens("architect_design") == DEFAULT_MAX_TOKENS == 32_000
    lowered = Settings(
        lorekeeper_python=Path("/x"),
        models={"architect_design": config.RoleModel(id="m", max_tokens=8_000)},
    )
    assert (
        lowered.sketch_response_tokens("architect_design") == 8_000
    ), "criterion 1: clamps to the role"

    # --- 2. the largest response per role ---------------------------------------------------------------------
    implementing = _settings(tmp_path / "impl", AA_IMPLEMENT_CODE="1")
    assert (
        plan_only.largest_response_tokens("architect_design") == DEFAULT_MAX_TOKENS
    ), "criterion 2: the Architect (the role's own ceiling clamps the 80,000 constant)"
    assert (
        plan_only.largest_response_tokens("developer") == DEFAULT_MAX_TOKENS
    ), "criterion 2: a plan-only Developer"
    assert (
        implementing.largest_response_tokens("developer")
        == implementing.model_for("developer").max_tokens
    ), "criterion 2: an implementing Developer keeps its own ceiling"
    for role in ("architect_design", "developer"):
        # the detail ceiling is 64,000 and the default role's own 32,000 clamps it
        assert plan_only.segment_response_tokens(role) == min(
            DEFAULT_MAX_TOKENS, DEFAULT_SEGMENT_MAX_TOKENS
        ), "criterion 2: detail calls unchanged by the sketch ceiling"

    # --- 3. the read-timeout floor follows the sketch ---------------------------------------------------------
    # 1,454 s at the constant's 80,000
    assert thinking_read_timeout_floor(DEFAULT_SKETCH_MAX_TOKENS) == 1454
    assert thinking_read_timeout_floor(plan_only.sketch_response_tokens("architect_design")) == 654
    # At the default 32,000 ceiling the sketch ceiling equals the role's own, so the role is built
    # unchanged; at 80,000 it equals the role's own too, so that role is built unchanged as
    # well; at 128,000 the floor lowers it to 1,454 s.
    assert plan_only.built_model("architect_design") == plan_only.model_for("architect_design")
    raised = _settings(tmp_path / "raised", AA_MAX_TOKENS_ARCHITECT_DESIGN="80000")
    assert raised.model_for("architect_design").read_timeout == 1454
    assert raised.built_model("architect_design").read_timeout == 1454, "criterion 3: the floor"
    assert raised.built_model("architect_design") == raised.model_for("architect_design")
    assert plan_only.built_model("developer").read_timeout >= 654
    assert implementing.built_model("developer").read_timeout == thinking_read_timeout_floor(
        implementing.model_for("developer").max_tokens
    )
    # 32,000 / 654 s at the default (the clamp)
    assert plan_only.segment_model("architect_design").max_tokens == min(
        DEFAULT_MAX_TOKENS, DEFAULT_SEGMENT_MAX_TOKENS
    )
    assert plan_only.segment_model("architect_design").read_timeout == 654, "criterion 3: unchanged"
    assert thinking_read_timeout_floor(DEFAULT_MAX_TOKENS) == 654

    # --- 4. the engine applies the two ceilings and restores after each -----------------------------------------
    for spec, agent, role, size in (
        (DESIGN_SEGMENTS, _design_agent(batches=2), "architect_design", 1),
        (PLAN_SEGMENTS, _plan_agent(), "developer", None),
    ):
        await author_in_segments(agent, spec, "input", size=size, settings=plan_only)
        assert agent.calls[0].max_tokens == plan_only.sketch_response_tokens(
            role
        ), f"criterion 4: {role}'s sketch ran under the effective sketch ceiling"
        for call in agent.calls[1:]:
            # the detail ceiling as the role clamps it
            assert call.max_tokens == plan_only.segment_response_tokens(
                role
            ), f"criterion 4: {role}'s detail calls stay at the detail ceiling"

    # --- 5. the documents ---------------------------------------------------------------------------------------
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert re.search(r"654\s*s", text), f"criterion 5: {name} states the new floor"
