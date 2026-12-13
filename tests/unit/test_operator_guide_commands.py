"""How the operator guide writes its commands."""

from __future__ import annotations

import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "operator-guide.md"

VARIABLES = (
    "LOREKEEPER_AWS_REGION=",
    "LOREKEEPER_S3_VECTOR_BUCKET=",
    "LOREKEEPER_S3_KB_BUCKET=",
    "LOREKEEPER_AWS_PROFILE=",
)


def _text() -> str:
    return GUIDE.read_text(encoding="utf-8")


def _section(title: str) -> str:
    text = _text()
    start = text.index(f"## {title}\n")
    following = text.find("\n## ", start + 1)
    return text[start : following if following != -1 else len(text)]


def test_no_command_of_the_guide_carries_a_profile_prefix() -> None:
    assert re.findall(r"AWS_PROFILE=\S+ +\.?/?\.venv", _text()) == []


def test_python_commands_of_the_guide_start_at_the_venv_without_a_dot_slash() -> None:
    text = _text()
    assert "./.venv/bin/python" not in text
    assert ".venv/bin/python -m extensions.agentcore.client" in text


def test_the_local_checklist_states_the_store_variables_before_its_first_command() -> None:
    section = _section("Running arm B locally")
    before = section[: section.index(".venv/bin/python")]
    for variable in VARIABLES:
        assert variable in before, variable
    assert "project directory" in before


def test_the_agentcore_checklist_asks_for_no_store_variable_in_the_shell() -> None:
    section = _section("Running arm X on AgentCore")
    for variable in VARIABLES:
        assert variable not in section, variable
    assert "project directory" in section[: section.index(".venv/bin/python")]
