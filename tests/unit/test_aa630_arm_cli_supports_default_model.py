"""The Claude Code CLI pinned in the arm image supports the arms' default model.

A CLI older than the default model's minimum refuses the model before an arm's first turn. The
minimum CLI for the default model is recorded beside the model id; this scan keeps the image's pin
at or above it.
"""

from __future__ import annotations

import re
from pathlib import Path

from autonomous_agent import arm_provider

DOCKERFILE = (
    Path(__file__).resolve().parents[2]
    / "autonomous_agent"
    / "harness"
    / "arm_image"
    / "Dockerfile"
)


def _version(text: str) -> tuple[int, ...]:
    assert re.fullmatch(r"\d+(\.\d+){2}", text), text
    return tuple(int(part) for part in text.split("."))


def _pinned() -> str:
    found = re.search(
        r"^ARG CLAUDE_CODE_VERSION=(\S+)$", DOCKERFILE.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert found is not None, "the arm image no longer pins CLAUDE_CODE_VERSION"
    return found.group(1)


def test_the_minimum_cli_is_recorded_beside_the_default_model() -> None:
    assert arm_provider.DEFAULT_MODEL_ID == "us.anthropic.claude-fable-5-2"
    assert _version(arm_provider.MIN_CLI_FOR_DEFAULT_MODEL) >= (2, 1, 286)


def test_the_arm_image_pins_a_cli_that_supports_the_default_model() -> None:
    assert _version(_pinned()) >= _version(arm_provider.MIN_CLI_FOR_DEFAULT_MODEL)


def test_the_image_installs_the_pinned_cli() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert '"@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"' in text
