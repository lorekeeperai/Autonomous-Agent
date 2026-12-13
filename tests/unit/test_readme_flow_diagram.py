"""The README shows a run's flow as a Mermaid flowchart."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
FENCE = "```"
#: The stages of a run, in the order the flow shows them.
STAGES = (
    "Trigger",
    "Business Agent",
    "requirements gate",
    "Solutions-Architect",
    "design gate",
    "Developer Agent",
    "task gate",
    "integration",
    "run report",
)
#: A node declaration - an id directly followed by an opening bracket - and an edge between two ids.
DECLARED = re.compile(r"^\s*([A-Za-z][\w]*)\s*(?:\(\[|\{\{|\[)")
EDGE = re.compile(r"^\s*([A-Za-z][\w]*)\s*-\.?-+>?(?:\|[^|]*\|)?\s*([A-Za-z][\w]*)\s*$")


def flow() -> str:
    """The first Mermaid block of the README, without its fences."""
    text = README.read_text(encoding="utf-8")
    opening = FENCE + "mermaid\n"
    assert opening in text, "README.md holds no Mermaid block"
    return text.split(opening, 1)[1].split("\n" + FENCE, 1)[0]


def test_the_flow_names_every_stage_in_order() -> None:
    block = flow()
    assert block.lstrip().startswith("flowchart"), "the first Mermaid block is the run's flowchart"
    places = [block.find(stage) for stage in STAGES]
    assert -1 not in places, [stage for stage, place in zip(STAGES, places) if place == -1]
    assert places == sorted(places), "the stages are declared in the order they run"
    assert "→ Business Agent" not in README.read_text(encoding="utf-8"), "the text flow is gone"


def test_every_edge_names_a_declared_node() -> None:
    lines = flow().split("\n")
    declared = [found.group(1) for line in lines if (found := DECLARED.match(line))]
    assert len(declared) == len(set(declared)), "a node is declared twice"
    edges = [found.groups() for line in lines if (found := EDGE.match(line))]
    assert len(edges) >= len(STAGES) - 1
    unknown = sorted({name for edge in edges for name in edge} - set(declared))
    assert not unknown, f"an edge names a node that is not declared: {unknown}"
    reached = {target for _source, target in edges}
    assert not sorted(set(declared[1:]) - reached), "a node no edge reaches"
    assert flow().count('"') % 2 == 0, "a label's quotes are not closed"


def test_exit_criteria_readme_flow_as_a_diagram() -> None:
    test_the_flow_names_every_stage_in_order()
    test_every_edge_names_a_declared_node()
