"""The Architect prompt states the configured shape limits.

* `architect_design.md` carries named placeholders (`{{shape_max_depth}}`, `{{shape_max_p0}}`,
  `{{shape_p0_max_files}}`, `{{shape_p0_max_tasks}}`); `roles/factory` fills them from
  `settings.shape_thresholds` where the Architect's system prompt is assembled;
* with nothing configured the rendered sentence states the default limits;
* no `{{shape_` reaches the model; `shape.reask_prompt` states the same numbers;
* the Node integration brief does not run the repositories "in turn".
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.config import Settings, ShapeThresholds
from autonomous_agent.roles.factory import (
    _authoring_prompt,
    build_roles,
    fill_shape_limits,
    integration_brief,
    load_prompt,
)
from autonomous_agent.shape import ShapeReport, reask_prompt
from autonomous_agent.toolchain import NODE

pytestmark = pytest.mark.unit

AA_529_SENTENCE = (
    "Limits: a chain at most 3 stories deep, at most 1 P0, at most 5 paths in its `writes_under`, "
    "at most 6 tasks for it."
)
AA_529_LINES = (
    "Limits: a chain at most 3 stories\n   deep, at most 1 P0, at most 5 paths in its `writes_under`, "
    "at most 6 tasks for it. A sketch past\n   them is asked once more.\n"
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "0",
            "AA_FAN_OUT_DEVELOPERS": "0",
            **extra,
        }
    )


def test_default_prompt_states_the_default_limits() -> None:
    rendered = _authoring_prompt("architect_design")
    assert AA_529_SENTENCE in _flat(rendered)
    # Byte-identical to the default sentence, line breaks included.
    assert AA_529_LINES in fill_shape_limits(load_prompt("architect_design"))
    assert fill_shape_limits(load_prompt("architect_design")) in rendered
    # The raw file carries the placeholders, not the numbers.
    raw = load_prompt("architect_design")
    assert "{{shape_max_depth}}" in raw and "at most 3 stories deep" not in _flat(raw)


def test_configured_thresholds_reach_the_prompt(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        AA_SHAPE_MAX_DEPTH="4",
        AA_SHAPE_MAX_P0="2",
        AA_SHAPE_P0_MAX_FILES="7",
        AA_SHAPE_P0_MAX_TASKS="9",
    )
    assert settings.shape_thresholds == ShapeThresholds(
        max_depth=4, max_p0=2, p0_max_files=7, p0_max_tasks=9
    )
    roles = build_roles(settings, lorekeeper_tools=[], require_sandbox=False)
    prompt = _flat(roles.architect_design.system_prompt or "")
    assert (
        "Limits: a chain at most 4 stories deep, at most 2 P0, at most 7 paths in its "
        "`writes_under`, at most 9 tasks for it."
    ) in prompt
    assert AA_529_SENTENCE not in prompt
    # The segmented Architect is the same construction, so it states the same limits.
    segment = roles.architect_segment_factory(1)
    assert "at most 4 stories deep" in _flat(segment.system_prompt or "")


def test_no_placeholder_reaches_the_model(tmp_path: Path) -> None:
    assert "{{shape_" not in _authoring_prompt("architect_design")
    roles = build_roles(_settings(tmp_path), lorekeeper_tools=[], require_sandbox=False)
    for agent in (roles.architect_design, roles.architect_segment_factory(2)):
        prompt = agent.system_prompt or ""
        assert "{{shape_" not in prompt
        assert AA_529_SENTENCE in _flat(prompt)


@pytest.mark.parametrize(
    "limits", [ShapeThresholds(), ShapeThresholds(max_depth=5, max_p0=3, p0_max_files=8)]
)
def test_reask_prompt_states_the_same_numbers(limits: ShapeThresholds) -> None:
    prompt = _flat(_authoring_prompt("architect_design", thresholds=limits))
    reask = reask_prompt(
        ShapeReport(stories=6, depth=6, p0_count=1, findings=["depth: 6 > 3"]), limits
    )
    for told, asked in (
        (f"at most {limits.max_depth} stories deep", f"depth at most {limits.max_depth} stories"),
        (f"at most {limits.max_p0} P0", f"at most {limits.max_p0} P0"),
        (f"at most {limits.p0_max_files} paths", f"at most {limits.p0_max_files} paths per P0"),
    ):
        assert told in prompt, told
        assert asked in reask, asked


def test_node_integration_brief_no_longer_runs_repositories_in_turn() -> None:
    for bound in (2, 3, 10):
        brief = integration_brief(bound, toolchain=NODE)
        assert "in turn" not in brief, bound
        assert "one shell call per repository in the same turn" in brief
        assert "the start repository and each `scratch/<repo>`" in brief
