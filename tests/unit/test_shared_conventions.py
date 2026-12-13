"""Shared conventions in the structured design: the field.

A cross-story decision - a key prefix, an error-code family, a constructor signature, an event name, a
config key - is `UserStory.shared_conventions`, authored where stories are authored, rendered once in
`design.md`, asked for in the Architect prompt. Optional, so every recorded `design.json` loads.
"""

from __future__ import annotations

import json

from autonomous_agent.authoring import AuthoredStory
from autonomous_agent.contracts import (
    CONVENTION_KINDS,
    CONVENTION_NAME_MAX_CHARS,
    CONVENTION_NOTE_MAX_CHARS,
    CONVENTION_VALUE_MAX_CHARS,
    BlastRadius,
    Design,
    SharedConvention,
    UserStory,
)
from autonomous_agent.nodes.render import render_design
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_design_gate import GUIDANCE


def _story(sid: str, **overrides: object) -> UserStory:
    base: dict[str, object] = {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": f"Story {sid}",
        "description": f"Build {sid}.",
        "test_plan": ["it works"],
        "measurable_done": "done",
    }
    base.update(overrides)
    return UserStory.model_validate(base)


CACHE_KEYS = SharedConvention(
    name="cacheKeys",
    kind="key_prefix",
    value="cacheKeys.returnRequest(transferId) -> `returns:req:<transferId>`",
    owner="S-1",
    shared_with=["S-3", "S-4", "S-7"],
    note="every return record lives under one prefix",
)
STORE = SharedConvention(
    name="ReturnStore",
    kind="interface",
    value="new ReturnStore({ cache, ttl = 0, lockRetryMs = 100, lockWaitMs = 5000 })",
    owner="S-1",
    shared_with=[],
)


def test_the_field_is_optional_and_round_trips() -> None:
    """Absent, `null` and present all validate; the bounds are constants, never `max_length`."""
    plain = _story("S-1")
    assert plain.shared_conventions == []
    assert (
        UserStory.model_validate(
            {**plain.model_dump(), "shared_conventions": None}
        ).shared_conventions
        == []
    )
    owner = _story("S-1", shared_conventions=[CACHE_KEYS, STORE])
    again = UserStory.model_validate(json.loads(owner.model_dump_json()))
    assert again.shared_conventions == [CACHE_KEYS, STORE]
    assert again.shared_conventions[0].kind == "key_prefix"
    assert set(CONVENTION_KINDS) == {
        "interface",
        "key_prefix",
        "error_code",
        "event_name",
        "config_key",
        "module_path",
        "data_shape",
        "other",
    }
    assert (CONVENTION_NAME_MAX_CHARS, CONVENTION_VALUE_MAX_CHARS, CONVENTION_NOTE_MAX_CHARS) == (
        60,
        400,
        200,
    )
    # Soft bounds: an oversize value loads (the gate reports it), a schema has no max_length on it.
    huge = SharedConvention(name="x" * 80, kind="other", value="v" * 500, owner="S-1")
    assert len(huge.value) == 500
    schema = SharedConvention.model_json_schema()
    assert "maxLength" not in json.dumps(schema["properties"]["value"])
    # A design holding stories with and without the field validates.
    design = Design(
        markdown="o",
        stories=[owner, _story("S-3")],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="additive"),
    )
    assert (
        Design.model_validate(json.loads(design.model_dump_json())).stories[1].shared_conventions
        == []
    )


def test_authored_story_schema_shows_the_field() -> None:
    """The Architect's detail call writes stories through `AuthoredStory`: the field is in its schema
    with the kinds and the bounds spelled in the description the model reads."""
    schema = AuthoredStory.model_json_schema()
    assert "shared_conventions" in schema["properties"]
    text = json.dumps(schema)
    assert "key_prefix" in text and "error_code" in text
    description = schema["properties"]["shared_conventions"]["description"]
    assert "two or more stories" in description and "owner" in description


def test_render_design_prints_the_table_once_after_the_stories() -> None:
    design = Design(
        markdown="o",
        stories=[_story("S-1", shared_conventions=[CACHE_KEYS, STORE]), _story("S-3")],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="additive"),
    )
    text = render_design(design)
    assert text.count("## Shared conventions") == 1
    assert (
        text.index("## Stories")
        < text.index("## Shared conventions")
        < text.index("## Blast radius")
    )
    section = text[text.index("## Shared conventions") : text.index("## Blast radius")]
    assert "| Name | Kind | Value | Owner | Shared with |" in section
    assert (
        "| cacheKeys | key_prefix | cacheKeys.returnRequest(transferId) -> `returns:req:<transferId>` | S-1 | S-3, S-4, S-7 |"
        in section
    )
    assert (
        "| ReturnStore | interface | new ReturnStore({ cache, ttl = 0, lockRetryMs = 100, lockWaitMs = 5000 }) | S-1 | every story |"
        in section
    )
    bare = Design(
        markdown="o",
        stories=[_story("S-1")],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="additive"),
    )
    bare_text = render_design(bare)
    assert (
        "## Shared conventions" in bare_text
        and "none" in bare_text[bare_text.index("## Shared conventions") :]
    )


def test_architect_prompt_has_the_section_with_the_examples() -> None:
    prompt = load_prompt("architect_design")
    assert "## Shared conventions" in prompt
    section = prompt[prompt.index("## Shared conventions") : prompt.index("## Your work")]
    assert "two or more stories" in section
    assert "`shared_conventions`" in section
    assert "owner" in section and "shared_with" in section
    assert "cacheKeys" in section and "ReturnErrors" in section and "ReturnStore" in section
    assert "not the only place" in section or "never the only place" in section
    assert len(section.splitlines()) <= 22, len(section.splitlines())
