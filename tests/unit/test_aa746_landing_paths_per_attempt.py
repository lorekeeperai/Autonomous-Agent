"""A story's landing entries are read per attempt.

The landing entry carries its `attempt`; the landing fact per path and the recovery read the
entries of the story's latest attempt - its paths, against its patch. A single entry without
paths keeps the whole-patch check, and the entries of a ledger that carry no attempt are read
together.

Real `git` on a repository under `tmp_path`; no AWS call. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.agent_protocol import KIND_CHILD, AgentSpec
from autonomous_agent.nodes.dev_pool import (
    latest_landing_entries,
    note_partial,
    partial_landing_paths,
)
from extensions.agentcore import local_tree
from extensions.agentcore.constants import STORY_PATCH
from extensions.agentcore.dispatcher import AgentCoreDispatcher
from tests.unit.test_dispatcher_origin import _with_origin


def _change(path: str, before: str, after: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1 +1 @@\n"
        f"-{before}\n"
        f"+{after}\n"
    )


def _land(d: AgentCoreDispatcher, story: str, attempt: int, patch: str) -> dict[str, Any]:
    spec = AgentSpec(
        kind=KIND_CHILD, role="developer", label=f"developer[{story}]", attempt=attempt, story=story
    )
    agent_dir = d.agent_dir_for(spec)
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / STORY_PATCH).write_text(patch, encoding="utf-8")
    return d.land(agent_dir, spec)


# --- the ledger's reading -----------------------------------------------------------------------


def _ledger(*entries: dict[str, Any]) -> dict[str, Any]:
    ledger: dict[str, Any] = {}
    for entry in entries:
        note_partial(ledger, landing=entry)  # type: ignore[arg-type]
    return ledger


def test_the_landing_entry_keeps_its_attempt() -> None:
    ledger = _ledger(
        {"story": "S-1", "error": "e", "patch": "p1", "paths": ["a.txt"], "attempt": 2}
    )
    assert ledger["partial"]["landing"] == [
        {"story": "S-1", "error": "e", "patch": "p1", "paths": ["a.txt"], "attempt": 2}
    ]
    plain = _ledger({"story": "S-1", "error": "e"})
    assert plain["partial"]["landing"] == [{"story": "S-1", "error": "e"}]


def test_an_earlier_attempt_without_paths_does_not_hide_the_latest_paths() -> None:
    ledger = _ledger(
        {"story": "S-1", "error": "nothing landed", "patch": "p1", "attempt": 1},
        {"story": "S-1", "error": "kept", "patch": "p2", "paths": ["lib.txt"], "attempt": 2},
    )
    assert partial_landing_paths(ledger) == {"S-1": ["lib.txt"]}
    assert [e["patch"] for e in latest_landing_entries(ledger)["S-1"]] == ["p2"]


def test_the_paths_of_an_earlier_attempt_are_not_read_with_the_latest() -> None:
    ledger = _ledger(
        {"story": "S-1", "error": "kept", "patch": "p1", "paths": ["lib.txt"], "attempt": 1},
        {"story": "S-1", "error": "kept", "patch": "p2", "paths": ["other.txt"], "attempt": 2},
        {"story": "S-2", "error": "kept", "patch": "q1", "paths": ["z.txt"], "attempt": 1},
    )
    assert partial_landing_paths(ledger) == {"S-1": ["other.txt"], "S-2": ["z.txt"]}


def test_a_latest_attempt_without_paths_is_the_whole_story() -> None:
    ledger = _ledger(
        {"story": "S-1", "error": "kept", "patch": "p1", "paths": ["lib.txt"], "attempt": 1},
        {"story": "S-1", "error": "nothing landed", "patch": "p2", "attempt": 2},
    )
    assert partial_landing_paths(ledger) == {"S-1": None}
    single = _ledger({"story": "S-1", "error": "nothing landed", "patch": "p1", "attempt": 1})
    assert partial_landing_paths(single) == {"S-1": None}


def test_a_ledger_without_attempt_numbers_is_read_as_before() -> None:
    union = _ledger(
        {"story": "S-1", "error": "kept", "patch": "p1", "paths": ["lib.txt"]},
        {"story": "S-1", "error": "kept", "patch": "p2", "paths": ["other.txt"]},
    )
    assert partial_landing_paths(union) == {"S-1": ["lib.txt", "other.txt"]}
    whole = _ledger(
        {"story": "S-1", "error": "nothing landed", "patch": "p1"},
        {"story": "S-1", "error": "kept", "patch": "p2", "paths": ["lib.txt"]},
    )
    assert partial_landing_paths(whole) == {"S-1": None}
    assert [e["patch"] for e in latest_landing_entries(whole)["S-1"]] == ["p1", "p2"]
    assert latest_landing_entries(None) == {} and latest_landing_entries({"partial": 3}) == {}


# --- the dispatcher's recovery ------------------------------------------------------------------


def test_recovery_checks_the_latest_attempts_paths_against_the_latest_patch(
    tmp_path: Path,
) -> None:
    """Attempt 1 of S-1: nothing lands (no paths). Attempt 2: one change lands, an added file is
    kept as the tree had it (paths). A later story edits the path that landed and writes the kept
    file as attempt 2 wrote it: the story is recovered on the latest attempt's paths."""
    d, ledger, _ = _with_origin(tmp_path, {})
    assert _land(d, "S-0", 1, local_tree.new_file_section("lib.txt", "base\n"))["applied"]
    first = _change("README.md", "hello", "hello first") + _change("gone.txt", "x", "y")
    assert not _land(d, "S-1", 1, first)["applied"]
    assert partial_landing_paths(ledger) == {"S-1": None}
    second = _change("README.md", "hello", "hello again") + local_tree.new_file_section(
        "lib.txt", "extended\n"
    )
    assert _land(d, "S-1", 2, second)["applied"]
    assert [e.get("attempt") for e in ledger["partial"]["landing"]] == [1, 2]
    assert partial_landing_paths(ledger) == {"S-1": ["lib.txt"]}
    later = _change("README.md", "hello again", "hello once more") + _change(
        "lib.txt", "base", "extended"
    )
    assert _land(d, "S-2", 1, later)["applied"]
    assert ledger["partial"]["landing"] == []
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-2]"}]
    assert ledger["complete"] is True


def test_a_single_entry_without_paths_keeps_the_whole_patch_check(tmp_path: Path) -> None:
    d, ledger, _ = _with_origin(tmp_path, {})
    nothing = _change("README.md", "hello", "hello again") + _change("lib.txt", "base", "extended")
    assert not _land(d, "S-1", 1, nothing)["applied"]
    assert _land(d, "S-2", 1, local_tree.new_file_section("lib.txt", "extended\n"))["applied"]
    # `lib.txt` is as S-1 wrote it, `README.md` is not: the whole patch is the check.
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"]
    assert ledger["complete"] is False
