"""The paste-ready prompt in the insights document's How-to-read block - collect, edit, check,
mark, report; never a run.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / ".sdd" / "insights.md"
COMMANDS = (
    "python .sdd/insights.py collect",
    "python .sdd/insights.py check",
    "python .sdd/insights.py mark",
)


def test_the_document_carries_the_same_instructions_as_a_prompt() -> None:
    text = DOC.read_text(encoding="utf-8")
    how = text.split("## How to read", 1)[1].split("\n## ", 1)[0]
    assert "/lk-insights" in how
    block = how.split("```text\n", 1)[1].split("```", 1)[0]
    assert len(block.strip().splitlines()) == 3
    for command in COMMANDS:
        assert command in block, command
    assert "nothing new since" in block and "never launch a run" in block
