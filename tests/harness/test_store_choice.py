"""A launch that names no source asks the store which code the prompt is about."""

from __future__ import annotations

import io
import json
from typing import Any, Self

import pytest

from autonomous_agent.corpus_registry import commands
from autonomous_agent.harness import adhoc_arm

pytestmark = pytest.mark.unit

PROMPT = "Let a customer pay the shortfall by card."


class Store:
    """The store client `store_choice` opens: one `search_spaces` answer, or a failure."""

    def __init__(self, ranked: list[str] | Exception) -> None:
        self.ranked = ranked
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def list_tools_sync(self) -> list[Any]:
        return []

    def call_tool_sync(self, _use: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((tool, arguments))
        if isinstance(self.ranked, Exception):
            raise self.ranked
        rows = [{"space_id": space_id} for space_id in self.ranked]
        return {"content": [{"text": json.dumps(rows)}]}


def seams(*hyperspaces: tuple[str, list[str]]) -> commands.Seams:
    return commands.Seams(
        read_hyperspaces=lambda: [
            {"id": identifier, "name": identifier, "space_ids": list(space_ids)}
            for identifier, space_ids in hyperspaces
        ],
        list_spaces=list,
        now=lambda: "2026-11-25T08:00:00Z",
    )


SHOP = ("Shop", ["orders@main", "billing@main"])
RAIL = ("Rail", ["trains", "seats"])


def choose(store: Store, *hyperspaces: tuple[str, list[str]]) -> tuple[tuple[str, str], str]:
    out = io.StringIO()
    chosen = adhoc_arm.store_choice(PROMPT, seams(*hyperspaces), open_store=lambda: store, out=out)
    return chosen, out.getvalue()


def test_the_hyperspace_of_the_first_ranked_space_is_chosen_and_said() -> None:
    store = Store(["billing@main", "trains@master", "orders@main"])
    chosen, said = choose(store, SHOP, RAIL)
    assert chosen == ("hyperspace", "Shop")
    assert store.calls == [("search_spaces", {"query": PROMPT, "limit": adhoc_arm.SEARCH_LIMIT})]
    assert said == (
        "source: hyperspace Shop (chosen by the store from the prompt: billing@main; "
        "next: trains@master, orders@main)\n"
    )


def test_a_hyperspace_that_lists_a_space_without_its_branch_still_holds_it() -> None:
    chosen, _ = choose(Store(["seats@master"]), SHOP, RAIL)
    assert chosen == ("hyperspace", "Rail")


def test_a_space_no_hyperspace_holds_is_launched_alone() -> None:
    chosen, said = choose(Store(["lonely@main"]), SHOP, RAIL)
    assert chosen == ("space", "lonely@main")
    assert said.startswith("source: space lonely@main (chosen by the store from the prompt")


def test_no_answer_is_refused_naming_what_can_be_typed() -> None:
    with pytest.raises(ValueError) as refusal:
        choose(Store([]), SHOP, RAIL)
    line = str(refusal.value)
    assert "the store named no repository for this prompt" in line
    assert "--hyperspace <id> (the store holds: Rail, Shop)" in line
    assert "--space <space id>" in line and "--corpus <name>" in line and "\n" not in line


def test_a_store_that_cannot_be_asked_is_refused_with_its_reason() -> None:
    with pytest.raises(ValueError) as refusal:
        choose(Store(RuntimeError("no session\nopened")), SHOP)
    line = str(refusal.value)
    assert "the store could not be asked (RuntimeError: no session opened)" in line
    assert "--hyperspace <id>" in line and "\n" not in line


def test_a_first_space_held_by_two_hyperspaces_is_refused_naming_both() -> None:
    both = ("Mall", ["orders@main"])
    with pytest.raises(ValueError) as refusal:
        choose(Store(["orders@main"]), SHOP, both)
    line = str(refusal.value)
    assert "orders@main, is held by several hyperspaces (Mall, Shop)" in line
    assert "--hyperspace Mall | --hyperspace Shop" in line
