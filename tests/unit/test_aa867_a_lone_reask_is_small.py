"""A lone re-ask is small.

The lone call carries a system prompt of its own, the one output tool and the story: no tool of
the role, nothing of its brief - the role's system prompt and tool definitions would be many
times the request, and a cache write, because the output tool that opens the cached prefix is not
the segment's. Its request names a length to aim for under the cap and the identifiers that have
to survive. The check of the rewrite against the first text is the code's.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

from strands import Agent, tool

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_OVERAGE_ACCEPTED_CHARS,
    contract_identifiers,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    LONE_REQUEST_MAX_CHARS,
    LONE_SYSTEM_PROMPT,
    LONE_SYSTEM_PROMPT_MAX_CHARS,
    LONE_TARGET_CHARS,
    SEGMENT_STORY_REASK,
    TRACE_NODE,
    author_in_segments,
    lone_fields_prompt,
    lone_reask_prompt,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_use_chunks
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

SENTENCE = "The ledger module exports `settle(order)` and raises `E_DUPLICATE` on a repeat. "
OVER = DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 60
SHORT = "Edit `Ledger.java`; export `settle(order)`; raise `E_DUPLICATE` on a repeat."
OTHER = "Edit `Report.java`; export `summary(day)` for the reports page."
#: A role's brief as a real one is sized: tens of thousands of characters.
ROLE_BRIEF = "You are the stand-in architect. " + "Search the store before you design. " * 900
CHARS_PER_TOKEN = 4


def _described(chars: int) -> str:
    """Whole sentences, then a last one padded so the text is exactly `chars` long."""
    body = SENTENCE * (chars // len(SENTENCE) - 1)
    return body + "It keeps " + "x" * (chars - len(body) - 10) + "."


LONG = _described(DESCRIPTION_MAX_CHARS + OVER)


@tool
def search_code(query: str) -> str:
    """Search the knowledge store for code. A stand-in for a store tool, with a definition as
    long as a real one's: what it searches, how results are ranked, what a result holds, when
    to prefer it over a file lookup, and what a query should and should not name."""
    return query


@tool
def shell(command: str) -> str:
    """Run a command in the sandbox. A stand-in for a shell tool."""
    return command


class MeasuringModel(ScriptedModel):
    """`ScriptedModel` that also keeps the system prompt and the whole tool definitions of each
    request, and reports as input tokens what the request weighs - its characters over four."""

    async def stream(  # type: ignore[override]
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict[str, Any]]:
        chars = (
            len(system_prompt or "")
            + sum(len(json.dumps(s)) for s in tool_specs or [])
            + len(json.dumps(messages))
        )
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tool_specs": [s.get("name") for s in (tool_specs or [])],
                "system_prompt": system_prompt,
                "chars": chars,
            }
        )
        assert self.script, f"the loop made an unscripted model call number {len(self.calls)}"
        name, payload = self.script.pop(0)
        for chunk in _tool_use_chunks(f"tooluse_{len(self.calls):03d}", name, payload):
            if "metadata" in chunk:
                tokens = chars // CHARS_PER_TOKEN
                chunk["metadata"]["usage"] = {
                    "inputTokens": tokens,
                    "outputTokens": 500,
                    "totalTokens": tokens + 500,
                }
            yield chunk


def _one(ident: str, **changes: Any) -> dict[str, Any]:
    return {**story(ident).model_dump(), **changes}


def _agent(model: ScriptedModel, led: Any) -> Agent:
    return Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt=ROLE_BRIEF,
        tools=[search_code, shell],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )


def _reask_event(led: Any) -> dict[str, Any]:
    (event,) = [
        e
        for e in read_trace(led)
        if e.get("node") == TRACE_NODE and e.get("phase") == SEGMENT_STORY_REASK
    ]
    return event


def _text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(block.get("text", ""))
        for message in messages
        for block in message.get("content", [])
        if isinstance(block, dict)
    )


def test_the_lone_system_prompt_is_short_and_says_the_job() -> None:
    assert LONE_SYSTEM_PROMPT_MAX_CHARS <= 1_500
    assert 0 < len(LONE_SYSTEM_PROMPT) <= LONE_SYSTEM_PROMPT_MAX_CHARS
    assert "identifier" in LONE_SYSTEM_PROMPT and "output tool" in LONE_SYSTEM_PROMPT
    assert "search" not in LONE_SYSTEM_PROMPT.lower(), "no tool to search with is handed"


def test_the_lone_prompt_states_the_cap_the_length_a_target_under_it_and_the_names() -> None:
    prompt = lone_reask_prompt("S1", "Settle an order", LONG)
    assert f"{len(LONG):,} characters" in prompt, "the measured length"
    assert f"the cap is {DESCRIPTION_MAX_CHARS:,} characters" in prompt
    assert f"{len(LONG) - DESCRIPTION_MAX_CHARS:,} characters over" in prompt, "the overage"
    assert LONE_TARGET_CHARS < DESCRIPTION_MAX_CHARS
    assert LONE_TARGET_CHARS >= DESCRIPTION_MAX_CHARS * 8 // 10, "a margin, not a second cap"
    assert f"at most {LONE_TARGET_CHARS:,} characters" in prompt, "the target"
    assert f"{len(LONG) - LONE_TARGET_CHARS:,} characters" in prompt, "the cut that reaches it"
    names = contract_identifiers(LONG)
    assert names == ["settle", "E_DUPLICATE"]
    assert all(
        f"`{name}`" in prompt.split("## The description as you wrote it")[0] for name in names
    )
    assert "Segment " not in prompt and "Overview" not in prompt


def test_the_lone_fields_prompt_states_the_target_and_the_names_of_its_description() -> None:
    item = story("S1").model_copy(update={"emits": ["an event that tells the reports page"]})
    fields = {"emits": {"entries": list(item.emits), "refusal": "1 entry is not an identifier"}}
    prompt = lone_fields_prompt(item, LONG, fields)
    assert f"at most {LONE_TARGET_CHARS:,} characters" in prompt
    assert "`settle`" in prompt and "`E_DUPLICATE`" in prompt
    without = lone_fields_prompt(item, None, fields)
    assert "at most" not in without.split("## `emits`")[0], "no target where nothing is rewritten"


async def test_the_lone_request_holds_no_tool_of_the_role_and_none_of_its_brief(
    tmp_path: Path,
) -> None:
    model = MeasuringModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=LONG), _one("S2", description=OTHER)]},
            ),
            ("DescriptionRewrite", {"description": SHORT}),
        ]
    )
    led, _ = _ledger(tmp_path)
    agent = _agent(model, led)
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=2, ledger=led)
    assert [s.description for s in design.stories] == [SHORT, OTHER]

    detail, alone = model.calls[1], model.calls[2]
    assert "search_code" in detail["tool_specs"] and detail["system_prompt"] == ROLE_BRIEF
    assert alone["tool_specs"] == ["DescriptionRewrite"], "the one output tool, nothing else"
    assert alone["system_prompt"] == LONE_SYSTEM_PROMPT
    assert len(alone["messages"]) == 1
    assert _text(alone["messages"]) == lone_reask_prompt("S1", story("S1").title, LONG)

    # The role is itself again after the ask: its brief and its tools, for the next segment.
    assert agent.system_prompt == ROLE_BRIEF
    assert sorted(agent.tool_registry.registry) == ["search_code", "shell"]

    (row,) = _reask_event(led)["alone"]
    assert alone["chars"] <= LONE_REQUEST_MAX_CHARS + len(LONG)
    assert row["request_tokens"] == alone["chars"] // CHARS_PER_TOKEN
    assert row["request_tokens"] < 3_000, "a few thousand tokens, not the role's twenty"
    assert row["request_tokens"] * 5 < detail["chars"] // CHARS_PER_TOKEN, "a fraction of it"
    assert row["request_chars"] == alone["chars"] - len(json.dumps(alone["messages"])) + len(
        _text(alone["messages"])
    ), "by construction: the system prompt, the one tool definition, the request"
    assert row["request_chars"] <= LONE_REQUEST_MAX_CHARS + len(LONG)


async def test_the_role_is_restored_when_the_lone_ask_fails(tmp_path: Path) -> None:
    model = MeasuringModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=LONG)]}),
            ("NoSuchTool", {}),
            ("NoSuchTool", {}),
            ("NoSuchTool", {}),
        ]
    )
    led, _ = _ledger(tmp_path)
    agent = _agent(model, led)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert agent.system_prompt == ROLE_BRIEF
    assert sorted(agent.tool_registry.registry) == ["search_code", "shell"]
    (row,) = _reask_event(led)["alone"]
    assert row["why"] and row["taken"] is False


async def test_a_second_answer_over_the_cap_is_cut_and_no_third_call_is_made(
    tmp_path: Path,
) -> None:
    still = _described(DESCRIPTION_MAX_CHARS + 90)
    model = MeasuringModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=LONG)]}),
            ("DescriptionRewrite", {"description": still}),
            ("DescriptionRewrite", {"description": still}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led
    )
    (written,) = design.stories
    assert len(written.description) <= DESCRIPTION_MAX_CHARS
    assert not model.script and len(model.calls) == 4, "sketch, details, two lone answers: no more"
    assert [c["tool_specs"] for c in model.calls[2:]] == [["DescriptionRewrite"]] * 2
    (row,) = _reask_event(led)["alone"]
    assert row["refused_again"] is True and row["took"] == "rewrite_cut"
