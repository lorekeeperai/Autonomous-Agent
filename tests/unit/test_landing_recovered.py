"""A later patch recovers a failed landing.

After every successful landing the dispatcher checks each story still under `partial.landing`: when
its `story.patch` reverse-applies cleanly on the tree, every change it carried is present - the entry
moves to `partial.recovered`, one `efs/recovered` event is written and, with nothing else partial,
`ledger["complete"]` is restored. Real `git` on a repository under `tmp_path`; no AWS call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.harness.abx_harness import COMPLETION_FROM_LEDGER, Completion, _with_partial
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.dev_pool import note_partial, note_recovered
from extensions.agentcore import local_tree
from extensions.agentcore.constants import EFS_NODE
from extensions.agentcore.dispatcher import LEDGER_ORIGIN_KEY
from tests.unit.test_agentcore_dispatcher import _dispatcher
from tests.unit.test_dispatcher_origin import (
    PatchClient,
    PatchSession,
    _estate,
    _git,
    _landed_events,
    _members_json,
    _story_patch,
    _with_origin,
)

#: S-1 changes a file another story creates: refused until that story lands.
DEPENDENT_CHANGE = (
    "diff --git a/lib.txt b/lib.txt\n"
    "--- a/lib.txt\n"
    "+++ b/lib.txt\n"
    "@@ -1 +1 @@\n"
    "-base\n"
    "+extended\n"
)


def _recovered_events(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)  # type: ignore[arg-type]
        if e.get("node") == EFS_NODE and e.get("phase") == "recovered"
    ]


def test_note_partial_keeps_the_patch_and_note_recovered_moves_the_entry() -> None:
    ledger: dict[str, Any] = {}
    note_partial(ledger, landing={"story": "S-1", "error": "e1", "patch": "/p/s1"})
    note_partial(ledger, landing={"story": "S-2", "error": "e2"})
    assert ledger["partial"]["landing"] == [
        {"story": "S-1", "error": "e1", "patch": "/p/s1"},
        {"story": "S-2", "error": "e2"},
    ]
    note_recovered(ledger, "S-1", "developer[S-3]")
    assert ledger["partial"]["landing"] == [{"story": "S-2", "error": "e2"}]
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-3]"}]
    assert ledger["complete"] is False, "S-2 is still partial"
    note_recovered(ledger, "S-2", "developer[S-4]")
    assert ledger["partial"]["landing"] == []
    assert ledger["complete"] is True, "nothing partial is left"


def test_note_recovered_leaves_complete_false_while_stories_or_why_remain() -> None:
    ledger: dict[str, Any] = {}
    note_partial(ledger, stories=["S-9"], why="budget", landing={"story": "S-1", "error": "e"})
    note_recovered(ledger, "S-1", "developer[S-2]")
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-2]"}]
    assert ledger["complete"] is False
    note_recovered(None, "S-1", "x")  # no ledger: a no-op, never raises


def test_a_refused_story_whose_change_a_later_patch_delivers_is_recovered(tmp_path: Path) -> None:
    delivers = local_tree.new_file_section("lib.txt", "extended\n")
    d, ledger, _ = _with_origin(
        tmp_path, {"developer[S-1]": DEPENDENT_CHANGE, "developer[S-2]": delivers}
    )
    asyncio.run(d.build_child("S-1").invoke_async("build S-1"))
    [entry] = ledger["partial"]["landing"]
    assert entry["story"] == "S-1" and entry["patch"] == _story_patch(ledger, "S-1")
    assert ledger["complete"] is False
    asyncio.run(d.build_child("S-2").invoke_async("build S-2"))
    assert [e["applied"] for e in _landed_events(ledger)] == [False, True]
    assert ledger["partial"]["landing"] == []
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-2]"}]
    [event] = _recovered_events(ledger)
    assert event["story"] == "S-1" and event["by"] == "developer[S-2]"
    assert ledger["complete"] is True


def test_a_refused_story_whose_change_is_absent_stays_partial(tmp_path: Path) -> None:
    d, ledger, _ = _with_origin(
        tmp_path,
        {
            "developer[S-1]": DEPENDENT_CHANGE,
            "developer[S-2]": local_tree.new_file_section("lib.txt", "base\n"),
        },
    )
    for story in ("S-1", "S-2"):
        asyncio.run(d.build_child(story).invoke_async(f"build {story}"))
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"]
    assert "recovered" not in ledger["partial"]
    assert _recovered_events(ledger) == []
    assert ledger["complete"] is False


def _completion(built: int, partial: int = 0) -> Completion:
    return Completion(
        complete=partial == 0,
        stories_built=built,
        stories_partial=partial,
        stories_not_built=0,
        tasks_done=4,
        tasks_total=4,
        source=COMPLETION_FROM_LEDGER,
    )


def test_harness_counts_a_recovered_story_as_built() -> None:
    recovered = {"landing": [], "recovered": [{"story": "S-1", "by": "developer[S-2]"}]}
    assert _with_partial(_completion(2), recovered) == _completion(2)
    assert _with_partial(_completion(2), recovered, {"S-1": "built", "S-2": "built"}) == (
        _completion(2)
    )
    # A recovered story never counts partial even when an older entry still names it; the others do.
    mixed = {
        "landing": [{"story": "S-1", "error": "e"}, {"story": "S-2", "error": "e"}],
        "recovered": [{"story": "S-1", "by": "developer[S-3]"}],
    }
    counted = _with_partial(_completion(3), mixed)
    assert counted.complete is False and counted.stories_partial == 1 and counted.stories_built == 2


def test_a_members_root_recovers_per_repository_section(tmp_path: Path) -> None:
    bare, pins = _estate(tmp_path / "estate")
    dependent = (
        "diff --git a/beta/lib.txt b/beta/lib.txt\n"
        "--- a/beta/lib.txt\n"
        "+++ b/beta/lib.txt\n"
        "@@ -1 +1 @@\n"
        "-base\n"
        "+extended\n"
    )
    delivers = (
        "diff --git a/beta/lib.txt b/beta/lib.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/beta/lib.txt\n"
        "@@ -0,0 +1,1 @@\n"
        "+extended\n"
    )
    client = PatchClient(
        lambda sid, payload: PatchSession(
            {"developer[S-1]": dependent, "developer[S-2]": delivers}.get(payload["label"])
        )
    )
    d, ledger = _dispatcher(tmp_path, client)
    ledger[LEDGER_ORIGIN_KEY] = {
        "source": str(bare / "alpha.git"),
        "pin": pins["alpha"],
        "patches": [],
        "members": _members_json(bare, pins),
    }
    root = Path(ledger["workspace"])
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "clone", "-q", str(bare / "alpha.git"), "alpha")
    (root / "scratch").mkdir()
    asyncio.run(d.build_child("S-1").invoke_async("build S-1"))
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"]
    asyncio.run(d.build_child("S-2").invoke_async("build S-2"))
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-2]"}]
    assert ledger["complete"] is True


def test_status_md_shows_no_partial_after_a_full_recovery() -> None:
    """A partial record whose every landing was recovered reads complete in
    `status.md` - the recovered stories are listed, never as `complete: no (partial)`."""
    from autonomous_agent.nodes.terminal import _partial_section

    recovered = {
        "partial": {"landing": [], "recovered": [{"story": "S-4", "by": "role-integration-1"}]}
    }
    text = _partial_section(recovered)  # type: ignore[arg-type]
    assert "complete: no" not in text
    assert "S-4" in text and "recovered" in text.lower()
    still = {
        "partial": {
            "landing": [{"story": "S-5", "error": "boom"}],
            "recovered": [{"story": "S-4", "by": "x"}],
        }
    }
    text = _partial_section(still)  # type: ignore[arg-type]
    assert "complete: no (partial)" in text and "S-5" in text and "S-4" in text
