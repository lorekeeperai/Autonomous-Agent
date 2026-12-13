"""Forced tool-choice compatibility, end to end.

Six groups. Groups 1–5 read
the code; group 6 the three documents under `docs/`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from strands.models import BedrockModel
from strands.types.exceptions import StructuredOutputException

from autonomous_agent.contracts import Design
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SEGMENT_DONE,
    SEGMENT_FAILED,
    SEGMENT_RETRIED,
    author_in_segments,
)
from autonomous_agent.roles import factory
from autonomous_agent.roles.model import CompatibleBedrockModel, compatible_tool_choice
from tests.unit.test_forced_tool_choice import REFUSAL, _drain, _recording_stream
from tests.unit.test_roles import _build
from tests.unit.test_segment_ceiling_scope import _settings
from tests.unit.test_segment_retry import _led, _prose_agent
from tests.unit.test_segments import _segment_events

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")


async def test_exit_criteria_forced_tool_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. the rule ------------------------------------------------------------------------------------------
    assert compatible_tool_choice({"any": {}}) is None
    assert compatible_tool_choice({"tool": {"name": "X"}}) is None
    assert compatible_tool_choice({"auto": {}}) == {"auto": {}}
    assert compatible_tool_choice(None) is None

    # --- 2. the subclass hands the parent None for a forcing choice, the original otherwise -----------------
    seen: list[Any] = []
    monkeypatch.setattr(BedrockModel, "stream", _recording_stream(seen, refuse_forcing=True))
    model = CompatibleBedrockModel(
        model_id="us.anthropic.claude-fable-5-1", region_name="us-east-1"
    )
    for choice in ({"any": {}}, {"tool": {"name": "StoryDetails"}}, {"auto": {}}, None):
        await _drain(model.stream([], [], None, tool_choice=choice))
    assert seen == [None, None, {"auto": {}}, None], "criterion 2"

    # --- 3. the recorded refusal replays green: the refusing parent is never reached through the subclass -----
    plain = BedrockModel(model_id="us.anthropic.claude-fable-5-1", region_name="us-east-1")
    with pytest.raises(RuntimeError, match=re.escape(REFUSAL)):
        await _drain(plain.stream([], [], None, tool_choice={"any": {}}))
    assert (
        len(seen) == 5
    ), "criterion 3: the same stand-in refused the plain model and not the subclass"
    monkeypatch.undo()

    # --- 4. every role is built with it ---------------------------------------------------------------------
    captured: dict[str, Any] = {}
    real = factory.build_dispatch_research

    def capturing(build_researcher: Any, settings: Any, ledger: Any, *, role: str) -> Any:
        captured[role] = build_researcher
        return real(build_researcher, settings, ledger, role=role)

    monkeypatch.setattr(factory, "build_dispatch_research", capturing)
    roles = _build(tmp_path / "roles", implement_code=True).roles
    agents = [roles.business, roles.architect_design, roles.developer, roles.integration]
    agents.append(roles.developer_factory("S-1"))
    agents.extend(build(1, 1) for build in captured.values())
    assert (
        len(agents) == 7
    ), "criterion 4: three authoring roles, the Executer, a child, two researchers"
    assert all(isinstance(a.model, CompatibleBedrockModel) for a in agents), "criterion 4"
    monkeypatch.undo()

    # --- 5. a detail call without its output tool is re-asked once ------------------------------------------
    settings = _settings(tmp_path / "once")
    agent = _prose_agent({2})
    led = _led(tmp_path, "led-once")
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert isinstance(design, Design) and [s.id for s in design.stories] == ["S1", "S2"]
    assert agent.calls[2].history == [], "criterion 5: fresh conversation"
    events = _segment_events(led)
    assert [(e["phase"], e["segment"]) for e in events] == [
        (SEGMENT_RETRIED, 1),
        (SEGMENT_DONE, 1),
        (SEGMENT_DONE, 2),
    ], "criterion 5"
    assert "StructuredOutputException" in events[0]["why"]
    agent = _prose_agent({2, 3})
    led = _led(tmp_path, "led-twice")
    with pytest.raises(StructuredOutputException):
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
        )
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_RETRIED, SEGMENT_FAILED]

    # --- 6. the documents -----------------------------------------------------------------------------------
    for name in DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "CompatibleBedrockModel" in text, f"criterion 6: {name} names the model"
    architecture = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    coupling = architecture.split("## Strands SDK coupling", 1)[1].split("\n## ", 1)[0]
    assert (
        "roles/model.py" in coupling and "tool_choice" in coupling
    ), "criterion 6: the fourth coupling"
    assert (
        "test_forced_tool_choice.py" in coupling
    ), "criterion 6: the test to re-run before widening"
