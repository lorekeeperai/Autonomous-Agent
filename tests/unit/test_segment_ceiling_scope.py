"""Segment ceiling scope — the per-segment `max_tokens` is applied per call and restored after it.

`author_in_segments` lowers the live model's ceiling to the batch figure for a segment call only: a
ceiling left on the model would cap every later turn of that agent at a figure meant for three items.
`Settings.largest_response_tokens("developer")` says that role's largest response on an implementing
run is its own ceiling — the value its construction-time `read_timeout` covers.

These tests are written against `StubAgent`, which records the live ceiling *at each call*: a claim
about what the model was asked with, not about what was left on it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DEFAULT_SKETCH_MAX_TOKENS,
    SEGMENTED_ROLES,
    Settings,
)
from autonomous_agent.nodes import segments as segments_module
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    PLAN_SEGMENTS,
    TaskDetails,
    author_in_segments,
)
from tests.unit.test_segments import (
    StubAgent,
    _story_details,
    design_sketch,
    plan_sketch,
    task,
    task_skeleton,
)

#: What `StubModel` starts at — deliberately above every ceiling these tests resolve, so "restored"
#: cannot be confused with "set to the role's ceiling".
STUB_CEILING = 80_000


def _settings(tmp_path: Path, **extra: str) -> Settings:
    """Both configuration sources pinned, so the checkout's `autonomous_agent.toml` cannot decide a ceiling."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            # The 32,000 role ceiling these figures assume; the role default is 80,000
            # (`DEFAULT_MAX_TOKENS_BY_ROLE`).
            "AA_MAX_TOKENS": "32000",
            **extra,
        }
    )


def _design_agent(*, batches: int = 1, fails_on: int | None = None) -> StubAgent:
    """Two skeletons; one detail answer under the default batch size, two when the test asks `size=1`."""
    answers = (
        [_story_details("S1", "S2")]
        if batches == 1
        else [_story_details("S1"), _story_details("S2")]
    )
    return StubAgent([design_sketch("S1", "S2"), *answers], fails_on=fails_on)


def _plan_agent() -> StubAgent:
    sketch = plan_sketch(
        task_skeleton("1", "S1"), task_skeleton("2", "S1"), task_skeleton("3", "S2")
    )
    return StubAgent(
        [
            sketch,
            TaskDetails(tasks=[task("1", steps=[]), task("2", steps=[])]),
            TaskDetails(tasks=[task("3", steps=[])]),
        ]
    )


async def test_detail_calls_are_batch_sized_and_the_ceiling_is_restored_after_each(
    tmp_path: Path,
) -> None:
    """The detail ceiling during each detail call; the model reads its own ceiling again afterwards.

    The detail ceiling is 64,000, clamped by the role's own ceiling (`segment_response_tokens`), so the
    default role reads 32,000 here.
    """
    settings = _settings(tmp_path)
    agent = _design_agent(batches=2)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, settings=settings)
    assert [c.max_tokens for c in agent.calls[1:]] == [
        settings.segment_response_tokens("architect_design")
    ] * 2
    assert agent.model.config["max_tokens"] == STUB_CEILING


async def test_an_implementing_developer_sketches_at_its_own_ceiling(tmp_path: Path) -> None:
    """The code is written inside the sketch loop, at the role's ceiling."""
    # At the default the two ceilings coincide (the role's 32,000 clamps the 64,000 detail
    # constant), so the claim needs a role above the constant - 80,000
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_MAX_TOKENS_DEVELOPER="80000")
    own = settings.model_for("developer").max_tokens
    assert own > DEFAULT_SEGMENT_MAX_TOKENS, "the test needs the two ceilings to differ"
    assert settings.largest_response_tokens("developer") == own
    agent = _plan_agent()
    await author_in_segments(agent, PLAN_SEGMENTS, "the design", settings=settings)
    assert (
        agent.calls[0].max_tokens == own
    ), "the sketch call, where an implementing Developer writes code"
    assert [c.max_tokens for c in agent.calls[1:]] == [DEFAULT_SEGMENT_MAX_TOKENS] * 2
    assert agent.model.config["max_tokens"] == STUB_CEILING


async def test_a_plan_only_developer_and_the_architect_sketch_at_the_segment_ceiling(
    tmp_path: Path,
) -> None:
    """Skeletons are batch-sized, and so is the timeout their roles were built with."""
    settings = _settings(tmp_path)
    architect = _design_agent()
    await author_in_segments(architect, DESIGN_SEGMENTS, "brief", settings=settings)
    # The sketch has a ceiling of its own, `DEFAULT_SKETCH_MAX_TOKENS`.
    # the effective sketch ceiling (the role's own 32,000 clamps the 80,000 constant)
    assert architect.calls[0].max_tokens == settings.sketch_response_tokens("architect_design")
    assert architect.calls[0].max_tokens == min(DEFAULT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS)
    developer = _plan_agent()
    await author_in_segments(developer, PLAN_SEGMENTS, "the design", settings=settings)
    # the plan-only Developer's sketch: the same effective ceiling (its role's own 32,000 clamps 80,000)
    assert developer.calls[0].max_tokens == settings.sketch_response_tokens("developer")
    assert developer.calls[0].max_tokens == min(DEFAULT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS)
    assert (
        architect.model.config["max_tokens"] == developer.model.config["max_tokens"] == STUB_CEILING
    )


async def test_the_ceiling_is_restored_when_a_segment_fails(tmp_path: Path) -> None:
    """On the failure path: the exception propagates untouched, and the model is not left capped."""
    settings = _settings(tmp_path)
    agent = _design_agent(batches=2, fails_on=2)
    with pytest.raises(RuntimeError, match="Bedrock said no"):
        await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, settings=settings)
    # the detail ceiling as the role clamps it
    assert agent.calls[1].max_tokens == settings.segment_response_tokens("architect_design")
    assert agent.model.config["max_tokens"] == STUB_CEILING


@pytest.mark.parametrize("implementing", [False, True])
async def test_the_sketch_ceiling_is_the_figure_the_timeout_covers(
    tmp_path: Path, implementing: bool
) -> None:
    """The invariant: for every segmented role, the sketch runs under `largest_response_tokens`.

    That is the figure `Settings.built_model` derives the construction-time `read_timeout` from, so
    `max_tokens / rate <= read_timeout` holds for every call the engine makes.
    """
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1" if implementing else "0")
    for role, spec, agent in (
        ("architect_design", DESIGN_SEGMENTS, _design_agent()),
        ("developer", PLAN_SEGMENTS, _plan_agent()),
    ):
        assert spec.role == role
        await author_in_segments(agent, spec, "input", settings=settings)
        assert agent.calls[0].max_tokens == settings.largest_response_tokens(role), role
        for call in agent.calls[1:]:
            assert call.max_tokens == settings.segment_response_tokens(role), role


async def test_without_settings_the_ceiling_is_left_alone(tmp_path: Path) -> None:
    """No `Settings`, no mutation — a stand-in agent in a test keeps whatever it had."""
    agent = _design_agent()
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief")
    assert [c.max_tokens for c in agent.calls] == [STUB_CEILING] * 2
    assert agent.model.config["max_tokens"] == STUB_CEILING


async def test_exit_criteria_segment_ceiling_scope(tmp_path: Path) -> None:
    """The segment ceiling's scope end to end: applied per call, restored after it, for every segmented role."""
    plan_only = _settings(tmp_path / "plan")
    # The implementing Developer runs at 80,000 here, because at the default its own 32,000
    # clamps the 64,000 detail constant and the "sketch above the details" claim below needs the gap
    implementing = _settings(
        tmp_path / "impl", AA_IMPLEMENT_CODE="1", AA_MAX_TOKENS_DEVELOPER="80000"
    )
    # the Architect: sketch at the effective sketch ceiling (the role's 32,000 default clamps the 80,000
    # constant), details at the detail ceiling as the role clamps it, restored after
    architect = _design_agent(batches=2)
    await author_in_segments(architect, DESIGN_SEGMENTS, "brief", size=1, settings=plan_only)
    assert [c.max_tokens for c in architect.calls] == [
        plan_only.sketch_response_tokens("architect_design")
    ] + [plan_only.segment_response_tokens("architect_design")] * 2
    assert plan_only.sketch_response_tokens("architect_design") == min(
        DEFAULT_MAX_TOKENS, DEFAULT_SKETCH_MAX_TOKENS
    )
    assert architect.model.config["max_tokens"] == STUB_CEILING
    # the implementing Developer: sketch at its own ceiling, details at 16,000, restored after
    developer = _plan_agent()
    await author_in_segments(developer, PLAN_SEGMENTS, "the design", settings=implementing)
    assert developer.calls[0].max_tokens == implementing.model_for("developer").max_tokens
    assert developer.calls[0].max_tokens > DEFAULT_SEGMENT_MAX_TOKENS
    assert [c.max_tokens for c in developer.calls[1:]] == [DEFAULT_SEGMENT_MAX_TOKENS] * 2
    assert developer.model.config["max_tokens"] == STUB_CEILING
    # a failing detail call still restores
    failing = _design_agent(batches=2, fails_on=2)
    with pytest.raises(RuntimeError):
        await author_in_segments(failing, DESIGN_SEGMENTS, "brief", size=1, settings=plan_only)
    assert failing.model.config["max_tokens"] == STUB_CEILING
    # the sketch ceiling is the timeout's figure, every role, both settings
    for settings in (plan_only, implementing):
        for role, spec, agent in (
            ("architect_design", DESIGN_SEGMENTS, _design_agent()),
            ("developer", PLAN_SEGMENTS, _plan_agent()),
        ):
            await author_in_segments(agent, spec, "input", settings=settings)
            assert agent.calls[0].max_tokens == settings.largest_response_tokens(role)
    assert set(SEGMENTED_ROLES) == {"architect_design", "developer"}
    # no one-shot sizing helper; the ceiling is resolved per call
    assert not hasattr(segments_module, "_size_for_one_batch")
    assert callable(getattr(segments_module, "_ceiling", None))
    # the docs say so; README dated
    root = Path(__file__).resolve().parents[2]
    for doc in ("docs/gotchas.md", "docs/architecture.md"):
        assert "segments._ceiling" in (root / doc).read_text(), doc
