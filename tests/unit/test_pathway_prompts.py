"""Arm X's prompts carry the pathway question.

The Business prompt says a surface the ask names in plain words is in scope when the estate holds it and
the data you change reaches it today - find out how, by names and not only by calls, and record what you
looked at; the Architect's and the Developer's blast-radius step says the trace is a *floor* (the graph
records calls, not events, queues, shared tables, files or configuration) and sends them to the names the
change emits; both researchers answer the pathway question; the `blast_radius_of` tool description says
"call edges only". Every sentence is corpus-neutral and says search, read, record - never change.
"""

from __future__ import annotations

import re
from pathlib import Path

from autonomous_agent.grounding.space_blast_radius import build_blast_radius_tool
from autonomous_agent.roles.factory import (
    BUSINESS_RESEARCH_PROMPT,
    RESEARCH_PROMPT,
    load_prompt,
)
from tests.harness.test_pathway_rule import CORPUS_NOUNS, NO_IMPERATIVE

HEADING = "## Blast radius — a mandatory step"
FLOOR = (
    "the trace is a floor: the graph records calls, not events, queues, shared tables, files or "
    "configuration"
)


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _section(text: str) -> str:
    start = text.index(HEADING)
    after = text[start + len(HEADING) :]
    following = re.search(r"^## ", after, flags=re.MULTILINE)
    return HEADING + (after if following is None else after[: following.start()])


def _prompts() -> dict[str, str]:
    return {
        "business": load_prompt("business"),
        "business_research": load_prompt(BUSINESS_RESEARCH_PROMPT),
        "architect_design": load_prompt("architect_design"),
        "architect_research": load_prompt(RESEARCH_PROMPT),
        "developer": load_prompt("developer"),
    }


def test_business_says_a_named_surface_is_in_scope_when_the_data_reaches_it() -> None:
    text = _collapsed(load_prompt("business"))
    for phrase in (
        "A surface the ask names in plain words",
        "an actor, a place where something is seen, a channel something travels on",
        "is in scope when the estate holds it and the data you change reaches it today",
        "by names and not only by calls",
        "`search_code` across spaces",
        "`search_spaces` for the ask's words",
        "read the candidate's code",
        "record what you looked at",
        "The feature not existing there yet is never a reason to exclude it",
        # the two abstract examples
        "a role several services show a screen to",
        "a message that travels on a bus or sits in a shared table",
    ):
        assert phrase in text, phrase
    # The `assumption` row carries the evidence rule.
    assert "| `assumption` | 300 |" in text
    assert "an exclusion names the evidence you read" in text


def test_the_business_researcher_answers_the_pathway_question() -> None:
    text = _collapsed(load_prompt(BUSINESS_RESEARCH_PROMPT))
    for phrase in (
        "answer the pathway question",
        "how the data in question reaches it today",
        "not whether the feature exists there",
        "proves nothing",
    ):
        assert phrase in text, phrase


def test_architect_and_developer_call_the_trace_a_floor_and_ask_both_directions() -> None:
    for role in ("architect_design", "developer"):
        text = load_prompt(role)
        assert text.count(HEADING) == 1, role
        section = _section(text)
        collapsed = _collapsed(section)
        assert FLOOR in collapsed, f"{role}: step 2 does not call the trace a floor"
        assert "`upstream` and `downstream` both" in collapsed, f"{role}: step 0 asks one direction"
        assert (
            "emits" in collapsed and "read what you find before leaving it out" in collapsed
        ), role
        assert "Every service and file the trace reaches is in scope" in collapsed, role
        assert collapsed.endswith(
            "You may change any existing code. You may not leave what depends on it broken."
        ), role
        lines = section.strip().splitlines()
        assert len(lines) <= 25, f"{role}: the blast-radius step is {len(lines)} lines"
    architect = _collapsed(_section(load_prompt("architect_design")))
    for phrase in (
        "Lorekeeper to find, code to understand, Lorekeeper to confirm",
        "a consumer the graph did not show is as much in scope as one it did",
        "`shared_read`",
        "`dispatch_research`",
    ):
        assert phrase in architect, phrase
    developer = _collapsed(_section(load_prompt("developer")))
    assert "`search_code` the estate for its consumers" in developer


def test_the_architect_researcher_reports_emitted_names() -> None:
    text = _collapsed(load_prompt(RESEARCH_PROMPT))
    for phrase in ("what it **emits**", "the spaces whose code mentions those names", "name-level"):
        assert phrase in text, phrase


def test_the_tool_description_says_call_edges_only(tmp_path: Path) -> None:
    tool = build_blast_radius_tool(tmp_path, lambda *a, **k: "")
    description = " ".join(str(tool.tool_spec["description"]).split())
    assert "Call edges only" in description
    assert "events, queues, tables or files" in description
    assert "search names to find those" in description


def test_no_new_sentence_orders_a_change_and_no_corpus_noun_is_shipped(tmp_path: Path) -> None:
    texts = dict(_prompts())
    tool = build_blast_radius_tool(tmp_path, lambda *a, **k: "")
    texts["blast_radius_of"] = str(tool.tool_spec["description"])
    scoped = {
        "business": _collapsed(texts["business"]),
        "business_research": _collapsed(texts["business_research"]),
        "architect_design": _collapsed(_section(texts["architect_design"])),
        "architect_research": _collapsed(texts["architect_research"]),
        "developer": _collapsed(_section(texts["developer"])),
        "blast_radius_of": _collapsed(texts["blast_radius_of"]),
    }
    for name, text in scoped.items():
        hit = NO_IMPERATIVE.search(text)
        assert hit is None, f"{name}: {hit.group(0)!r}"
    for name, text in texts.items():
        lowered = text.lower()
        hits = [noun for noun in CORPUS_NOUNS if noun.lower() in lowered and noun != "ts-travel"]
        assert not hits, f"{name} names a corpus noun: {hits}"
