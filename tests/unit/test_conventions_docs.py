"""The operator documents state the shared-conventions feature."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "Shared conventions in the structured design"


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_the_gotchas_state_the_feature() -> None:
    gotchas = _text("docs/gotchas.md")
    block = gotchas[
        gotchas.index("## Validation and gates") : gotchas.index("## Instruments and accounting")
    ]
    assert FEATURE in block and "shared_conventions" in block and "shared/notes/S-1.md" in block
