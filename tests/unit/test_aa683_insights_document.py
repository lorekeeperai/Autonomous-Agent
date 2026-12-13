"""The insights document: the verified seed insights in the entry format, the five topics each
present with an honest Strength.

The document quotes real runs; this test reads the document only, through its own tool.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tests.harness.insights_tool import insights

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / ".sdd" / "insights.md"


def _entries() -> list[Any]:
    entries, _ = insights.parse_document(DOC.read_text(encoding="utf-8"))
    return [entry for entry in entries if entry.section != insights.RETIRED_SECTION]


def test_every_category_holds_an_insight() -> None:
    held = {entry.fields["Category"] for entry in _entries()}
    assert held == set(insights.CATEGORIES)


def test_each_of_the_operators_five_topics_is_present_with_an_honest_strength() -> None:
    entries = _entries()

    def one(category: str, needle: str) -> Any:
        found = [e for e in entries if e.fields["Category"] == category and needle in e.text]
        assert found, (category, needle)
        return found[0]

    # 1. multirepo against mono: no measuring run exists, so it ships as a hypothesis.
    assert one("Layout", "--start-repo").strength_form == "hypothesis, not yet measured"
    # 2. Fable 5.2 costs less than Fable 5.1 - one run per model, three things changed together.
    fable = one("Model and cost", "Fable 5.2")
    assert "0.8x" in fable.text and fable.strength_form == "observed once"
    assert "changed together" in fable.text
    # 3. the AgentCore session: the documented figure, and what the operator wrote.
    session = one("AgentCore", "2 vCPU")
    assert "8 GB" in session.text and "2 core 8vcpu" in session.text
    # 4. prompt tips for recall, 5. local against AgentCore.
    assert len([e for e in entries if e.fields["Category"] == "Prompt"]) >= 2
    assert len([e for e in entries if e.fields["Category"] == "Local against AgentCore"]) >= 2


def test_a_tip_resting_on_one_run_never_reads_measured() -> None:
    for entry in _entries():
        form = entry.strength_form
        assert form is not None, entry.ident
        counted = re.match(r"measured \(n = (\d+)\)", form)
        if counted:
            assert int(counted.group(1)) >= 2, entry.ident


def test_the_document_has_its_fixed_parts() -> None:
    text = DOC.read_text(encoding="utf-8")
    for heading in ("## How to read", "## Summary", "## Retired", "## Refresh log"):
        assert heading in text, heading
    for category in insights.CATEGORIES:
        assert f"\n## {category}\n" in text, category
    how = text.split("## How to read", 1)[1].split("\n## ", 1)[0]
    for word in ("measured (n = k)", "observed once", "hypothesis, not yet measured"):
        assert word in how, word
    # The git-ignored trees are named once, at the top, as readable on the operator's box only.
    assert "operator's box only" in how and text.count("operator's box only") == 1
    log = text.split("## Refresh log", 1)[1]
    assert re.search(r"^- \d\d/\d\d/\d{4}: ", log, re.MULTILINE)


def test_no_link_targets_the_memory_directory() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "/.claude/" not in text and "MEMORY.md" not in text


def test_durations_follow_the_operators_rule() -> None:
    """Under 60 s as seconds, `mm:ss` from 60 s, `h:mm:ss` from 60 min: no `75:10`, no `0:45`."""
    for entry in _entries():
        for clock in insights.CLOCK_RE.findall(entry.fields["Example"]):
            parts = [int(part) for part in clock.split(":")]
            assert all(part < 60 for part in parts[1:]), (entry.ident, clock)
            assert len(parts) == 3 or parts[0] < 60, (entry.ident, clock)
            assert any(parts[:-1]), (entry.ident, clock)
