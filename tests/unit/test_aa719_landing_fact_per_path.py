"""The landing result is recorded per path and a claim reads it for the claimed path.

The landing entry names the paths that are not in the tree as the patch wrote them (`paths`,
workspace-relative) whenever part of the patch landed - one failed section of a patch that spans
repositories, an unrelated added file kept as the tree had it - and a claim on another path of that
story stays ordered. An entry without `paths` - a patch of which nothing landed, a missing patch -
is read per story. With a dependency cycle between two claiming stories neither is the earlier one:
the claim reads unordered with its own reason.

Real `git` on repositories under `tmp_path`; no AWS call. Synthetic names only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from autonomous_agent.nodes.dev_pool import (
    CLAIMED_TWICE_MARK,
    ORDERED_BY_DEPENDS_ON,
    ORDERED_BY_FANOUT,
    PATH_CLAIMED_TWICE,
    PATH_EDITED_IN_ORDER,
    UNORDERED_CYCLE,
    UNORDERED_NOT_LANDED,
    UNORDERED_TOGETHER,
    DevPool,
    claim_reading,
    claimed_files,
    finding_counts,
    note_partial,
    note_recovered,
    partial_landing_paths,
    partial_landing_stories,
)
from extensions.agentcore import local_tree
from extensions.agentcore.dispatcher import LEDGER_ORIGIN_KEY
from tests.unit.test_agentcore_dispatcher import _dispatcher
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import Pool, fan_out_of, node_input, writes
from tests.unit.test_dispatcher_origin import (
    BAD_PATCH,
    NEW_FILE_PATCH,
    TWO_REPO_PATCH,
    UNKNOWN_REPO_PATCH,
    PatchClient,
    PatchSession,
    _estate,
    _git,
    _landed_events,
    _members_json,
    _with_origin,
)
from tests.unit.test_task_gate import implementation, task

SHARED = "svc/src/Shared.java"


def _claim(path: str, *stories: str) -> str:
    return (
        f"{path!r}{CLAIMED_TWICE_MARK}{len(stories)} stories ({', '.join(stories)}); the merged "
        "implementation lists it once, and nothing downstream reports a doubly-claimed path"
    )


def test_a_claim_on_a_landed_path_stays_ordered_when_another_path_of_the_story_failed() -> None:
    """The pure reading, no fixtures: S-1 started first; one path of its patch did not land."""
    schedule: set[frozenset[str]] = set()
    started = ["S-1", "S-2"]
    unlanded = {"S-1": ["scratch/beta/src/b.py"]}
    assert claim_reading(
        ["S-1", "S-2"], {}, schedule, unlanded=unlanded, started=started, path="alpha/src/a.py"
    ) == (True, ORDERED_BY_FANOUT, None, [])
    # The failed path itself reads unordered, with the reason and the story.
    assert claim_reading(
        ["S-1", "S-2"],
        {},
        schedule,
        unlanded=unlanded,
        started=started,
        path="scratch/beta/src/b.py",
    ) == (False, None, UNORDERED_NOT_LANDED, ["S-1"])
    # A claim spells its path as the child wrote it: by repository, with `./`, or absolute.
    for spelled in ("beta/src/b.py", "./scratch/beta/src/b.py", "/work/scratch/beta/src/b.py"):
        assert not claim_reading(
            ["S-1", "S-2"], {}, schedule, unlanded=unlanded, started=started, path=spelled
        )[0], spelled
    # Another file of the same name elsewhere is another path.
    assert claim_reading(
        ["S-1", "S-2"], {}, schedule, unlanded=unlanded, started=started, path="alpha/src/b.py"
    )[0]
    # The same under `depends_on`.
    depends = {"S-2": ["S-1"]}
    assert claim_reading(
        ["S-1", "S-2"], depends, None, unlanded=unlanded, path="alpha/src/a.py"
    ) == (True, ORDERED_BY_DEPENDS_ON, None, [])
    assert (
        claim_reading(
            ["S-1", "S-2"], depends, None, unlanded=unlanded, path="scratch/beta/src/b.py"
        )[2]
        == UNORDERED_NOT_LANDED
    )
    entries, kept = claimed_files(
        [_claim("alpha/src/a.py", "S-1", "S-2"), _claim("scratch/beta/src/b.py", "S-1", "S-2")],
        {},
        schedule,
        unlanded=unlanded,
        started=started,
    )
    assert entries == [
        {"path": "alpha/src/a.py", "stories": ["S-1", "S-2"], "ordered": True, "by": "fanout"},
        {
            "path": "scratch/beta/src/b.py",
            "stories": ["S-1", "S-2"],
            "ordered": False,
            "by": None,
            "reason": UNORDERED_NOT_LANDED,
            "not_landed": ["S-1"],
            "path_match": "trailing",  # no workspace on disk, so no path is placed
        },
    ]
    assert kept == [_claim("scratch/beta/src/b.py", "S-1", "S-2")]


def test_a_landing_fact_recorded_per_story_is_read_as_before() -> None:
    schedule: set[frozenset[str]] = set()
    started = ["S-1", "S-2"]
    # The story names alone, and a mapping whose story carries no paths.
    for unlanded in (["S-1"], {"S-1": None}):
        assert claim_reading(
            ["S-1", "S-2"], {}, schedule, unlanded=unlanded, started=started, path="any/file.py"
        ) == (False, None, UNORDERED_NOT_LANDED, ["S-1"]), unlanded
    # Without the claimed path a story with any unlanded path is unlanded.
    assert not claim_reading(
        ["S-1", "S-2"], {}, schedule, unlanded={"S-1": ["x.py"]}, started=started
    )[0]
    # The ledger: an entry without `paths` is the whole story, and wins over one with them.
    old: dict[str, Any] = {}
    note_partial(old, landing={"story": "S-1", "error": "error: patch failed"})
    assert old["partial"]["landing"] == [{"story": "S-1", "error": "error: patch failed"}]
    assert partial_landing_paths(old) == {"S-1": None}
    note_partial(old, landing={"story": "S-1", "error": "kept existing: a.py", "paths": ["a.py"]})
    assert partial_landing_paths(old) == {"S-1": None}
    assert partial_landing_paths(None) == {} and partial_landing_paths({"partial": 3}) == {}  # type: ignore[arg-type]


def test_the_ledger_entry_carries_the_paths_and_a_recovery_removes_them() -> None:
    ledger: dict[str, Any] = {}
    note_partial(
        ledger,
        landing={"story": "S-1", "error": "beta: e", "patch": "/p/s1", "paths": ["scratch/b.py"]},
    )
    note_partial(
        ledger, landing={"story": "S-1", "error": "kept existing: c.py", "paths": ["c.py"]}
    )
    note_partial(ledger, landing={"story": "S-2", "error": "e", "paths": []})
    assert ledger["partial"]["landing"][0] == {
        "story": "S-1",
        "error": "beta: e",
        "patch": "/p/s1",
        "paths": ["scratch/b.py"],
    }
    assert "paths" not in ledger["partial"]["landing"][2], "an empty list is no per-path fact"
    assert partial_landing_paths(ledger) == {"S-1": ["scratch/b.py", "c.py"], "S-2": None}
    # The per-story readers still name the story: it is partial whatever path failed.
    assert partial_landing_stories(ledger) == ["S-1", "S-2"]
    note_recovered(ledger, "S-1", "developer[S-3]")
    assert partial_landing_paths(ledger) == {"S-2": None}
    assert claim_reading(
        ["S-1", "S-3"], {}, set(), unlanded=partial_landing_paths(ledger), path="c.py"
    ) == (True, ORDERED_BY_FANOUT, None, [])


def test_a_dependency_cycle_between_two_claiming_stories_reads_unordered() -> None:
    cycle = {"S-1": ["S-2"], "S-2": ["S-1"]}
    assert claim_reading(["S-1", "S-2"], cycle, set()) == (False, None, UNORDERED_CYCLE, [])
    assert claim_reading(["S-1", "S-2"], cycle, None) == (False, None, UNORDERED_CYCLE, [])
    # Neither is the earlier one: no story is named as not landed.
    assert claim_reading(["S-1", "S-2"], cycle, set(), unlanded=["S-1", "S-2"]) == (
        False,
        None,
        UNORDERED_CYCLE,
        [],
    )
    # Through a third story too.
    ring = {"S-1": ["S-3"], "S-3": ["S-2"], "S-2": ["S-1"]}
    assert claim_reading(["S-1", "S-2"], ring, set())[2] == UNORDERED_CYCLE
    # A pair that ran together is still the first reason, whichever pair is read first.
    together = {frozenset(("S-1", "S-4")), frozenset(("S-2", "S-4"))}
    assert claim_reading(["S-1", "S-2", "S-4"], cycle, together)[2] == UNORDERED_TOGETHER
    assert claim_reading(["S-4", "S-1", "S-2"], cycle, together)[2] == UNORDERED_TOGETHER
    entries, kept = claimed_files([_claim("a.py", "S-1", "S-2")], cycle, set())
    assert entries == [
        {
            "path": "a.py",
            "stories": ["S-1", "S-2"],
            "ordered": False,
            "by": None,
            "reason": UNORDERED_CYCLE,
        }
    ]
    assert len(kept) == 1, "an unordered claim is a finding"
    assert finding_counts({"claimed_files": entries})["unordered_by"] == {UNORDERED_CYCLE: 1}
    assert UNORDERED_CYCLE == "dependency cycle"
    # One direction only is a design order.
    assert claim_reading(["S-1", "S-2"], {"S-2": ["S-1"]}, None) == (
        True,
        ORDERED_BY_DEPENDS_ON,
        None,
        [],
    )


# --- the writer: the local-first dispatcher's `land` ------------------------------------------


def test_land_records_the_failed_section_paths_of_a_patch_that_spans_repositories(
    tmp_path: Path,
) -> None:
    """One section applies, the other names a repository no member has: the entry names that
    section's paths, workspace-relative, and the event says the same."""
    bare, pins = _estate(tmp_path / "estate")
    client = PatchClient(
        lambda sid, payload: PatchSession(
            {"developer[S-1]": TWO_REPO_PATCH + UNKNOWN_REPO_PATCH}.get(payload["label"])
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
    [entry] = ledger["partial"]["landing"]
    assert entry["story"] == "S-1" and entry["paths"] == ["scratch/gamma/g.txt"]
    [event] = _landed_events(ledger)
    assert event["applied"] is False and event["unlanded_paths"] == ["scratch/gamma/g.txt"]
    unlanded = partial_landing_paths(ledger)
    assert unlanded == {"S-1": ["scratch/gamma/g.txt"]}
    # The sections that landed are in the tree: a later story's claim on them is ordered.
    assert (root / "alpha" / "src" / "a.py").read_text(encoding="utf-8") == "print('alpha2')\n"
    for landed in ("alpha/src/a.py", "scratch/beta/new.txt"):
        assert claim_reading(["S-1", "S-2"], {}, set(), unlanded=unlanded, path=landed)[0], landed
    assert claim_reading(["S-1", "S-2"], {}, set(), unlanded=unlanded, path="gamma/g.txt") == (
        False,
        None,
        UNORDERED_NOT_LANDED,
        ["S-1"],
    )


def test_land_records_a_kept_file_and_nothing_per_path_when_nothing_landed(tmp_path: Path) -> None:
    """A single tree: an added file the tree holds with other content is the one unlanded path; a
    patch that did not apply at all, and a missing patch, carry no per-path fact."""
    other = local_tree.new_file_section("NEW.txt", "another story's content\n")
    more = local_tree.new_file_section("docs/MORE.txt", "more\n")
    d, ledger, _ = _with_origin(
        tmp_path,
        {
            "developer[S-1]": NEW_FILE_PATCH,
            "developer[S-2]": other + more,
            "developer[S-3]": BAD_PATCH,
            "developer[S-4]": None,
        },
    )
    for story in ("S-1", "S-2", "S-3", "S-4"):
        asyncio.run(d.build_child(story).invoke_async(f"build {story}"))
    by_story = {e["story"]: e for e in ledger["partial"]["landing"]}
    assert sorted(by_story) == ["S-2", "S-3", "S-4"]
    assert by_story["S-2"]["paths"] == ["NEW.txt"]
    assert "paths" not in by_story["S-3"] and "paths" not in by_story["S-4"]
    events = {e["story"]: e for e in _landed_events(ledger)}
    assert events["S-2"]["applied"] is True and events["S-2"]["unlanded_paths"] == ["NEW.txt"]
    assert all("unlanded_paths" not in events[s] for s in ("S-1", "S-3", "S-4"))
    assert partial_landing_paths(ledger) == {"S-2": ["NEW.txt"], "S-3": None, "S-4": None}


# --- the reader: the fan-out ------------------------------------------------------------------


def _fan_out(paths: list[str] | None) -> dict[str, Any]:
    """Two stories the write sets serialise, both listing `SHARED`; S-1's landing entry holds
    `paths` (`None`: the entry of a ledger recorded per story)."""
    stories = (writes(story_of("S-1"), "svc/src"), writes(story_of("S-2"), "svc/src/deep"))
    pool = Pool(
        plans={
            s.id: slice_of(
                s.id,
                task("1", stories=[s.id], reqs=["R-1"], done=True),
                impl=implementation(files_modified=[SHARED], tests_added=[f"tests/{s.id}_test.py"]),
            )
            for s in stories
        }
    )
    ledger: dict[str, Any] = {}
    landing: dict[str, Any] = {"story": "S-1", "error": "peer: error: patch failed"}
    if paths is not None:
        landing["paths"] = paths
    note_partial(ledger, landing=landing)
    node = DevPool(pool, ledger)  # type: ignore[arg-type]
    return fan_out_of(asyncio.run(node.invoke_async(node_input(design_of(*stories)))))


def test_the_fan_out_reads_the_landing_for_the_claimed_path() -> None:
    record = _fan_out(["scratch/peer/Other.java"])
    assert record["claimed_files"] == [
        {"path": SHARED, "stories": ["S-1", "S-2"], "ordered": True, "by": "fanout"}
    ]
    assert record[PATH_EDITED_IN_ORDER] == 1 and record[PATH_CLAIMED_TWICE] == 0
    assert not [f for f in record["findings"] if CLAIMED_TWICE_MARK in f]
    for paths in ([SHARED], ["scratch/peer/Other.java", SHARED], None):
        record = _fan_out(paths)
        assert record["claimed_files"] == [
            {
                "path": SHARED,
                "stories": ["S-1", "S-2"],
                "ordered": False,
                "by": None,
                "reason": UNORDERED_NOT_LANDED,
                "not_landed": ["S-1"],
                # How the claim's spelling met a recorded path (no workspace on disk here).
                **({"path_match": "trailing"} if paths else {}),
            }
        ], paths
        assert record[PATH_EDITED_IN_ORDER] == 0 and record[PATH_CLAIMED_TWICE] == 1
