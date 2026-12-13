"""End-to-end test of landing overlapping stories.

One test, three numbered assertion groups:

1. two story patches adding the same file (identical) both land, the second with `skipped_identical`;
2. a differing duplicate lands the rest with `kept_existing` and a partial entry;
3. a refused story whose change a later patch delivered is recovered and the completion reads
   complete.

Driven through the AgentCore dispatcher's `land` with the fake session client of
`tests/unit/test_dispatcher_origin.py` on a real `git` repository; the completion is the harness's
`delivery_completion` over the ledger. No AWS call.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from autonomous_agent.harness.abx_harness import delivery_completion
from autonomous_agent.nodes.delivery import DELIVERY_ACCOUNT_KEY
from extensions.agentcore import local_tree
from tests.unit.test_dispatcher_origin import _landed_events, _with_origin

SHARED = "src/common/SharedError.txt"
DEPENDENT_CHANGE = (
    "diff --git a/lib.txt b/lib.txt\n"
    "--- a/lib.txt\n"
    "+++ b/lib.txt\n"
    "@@ -1 +1 @@\n"
    "-base\n"
    "+extended\n"
)


def _add(rel: str, body: str) -> str:
    return local_tree.new_file_section(rel, body)


def test_exit_criteria_landing_survives_overlap(tmp_path: Path) -> None:
    # 1. Identical duplicates: both land, the second skips the shared file.
    d, ledger, _ = _with_origin(
        tmp_path / "one",
        {
            "developer[S-1]": _add(SHARED, "shared\n") + _add("a.txt", "a\n"),
            "developer[S-2]": _add(SHARED, "shared\n") + _add("b.txt", "b\n"),
        },
    )
    for story in ("S-1", "S-2"):
        asyncio.run(d.build_child(story).invoke_async(f"build {story}"))
    first, second = _landed_events(ledger)
    assert first["applied"] is True and second["applied"] is True, "criterion 1: both land"
    assert second["skipped_identical"] == [SHARED], "criterion 1: the second skips the duplicate"
    assert (Path(ledger["workspace"]) / "b.txt").exists(), "criterion 1: the rest of S-2 landed"
    assert "partial" not in ledger, "criterion 1: an identical duplicate is a full landing"

    # 2. A differing duplicate: the rest lands, the tree's version stays, the story is partial.
    d, ledger, _ = _with_origin(
        tmp_path / "two",
        {
            "developer[S-1]": _add(SHARED, "shared\n"),
            "developer[S-2]": _add(SHARED, "other\n") + _add("b.txt", "b\n"),
        },
    )
    for story in ("S-1", "S-2"):
        asyncio.run(d.build_child(story).invoke_async(f"build {story}"))
    kept = _landed_events(ledger)[1]
    assert kept["applied"] is True and kept["kept_existing"] == [SHARED], "criterion 2"
    workspace = Path(ledger["workspace"])
    assert (workspace / "b.txt").exists() and (workspace / SHARED).read_text() == "shared\n"
    [entry] = ledger["partial"]["landing"]
    assert entry["story"] == "S-2" and SHARED in entry["error"], "criterion 2: a partial entry"

    # 3. A refused story recovered by a later patch; the harness reads the trial complete.
    d, ledger, _ = _with_origin(
        tmp_path / "three",
        {"developer[S-1]": DEPENDENT_CHANGE, "developer[S-2]": _add("lib.txt", "extended\n")},
    )
    asyncio.run(d.build_child("S-1").invoke_async("build S-1"))
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"]
    asyncio.run(d.build_child("S-2").invoke_async("build S-2"))
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-2]"}]
    assert ledger["complete"] is True, "criterion 3: the ledger's completion is restored"
    ledger[DELIVERY_ACCOUNT_KEY] = {
        "built": 2,
        "partial": 0,
        "not_built": 0,
        "tasks_done": 2,
        "tasks_total": 2,
    }
    completion = delivery_completion(ledger, None)
    assert completion.complete is True, "criterion 3: the harness reads the trial complete"
    assert completion.stories_built == 2 and completion.stories_partial == 0
