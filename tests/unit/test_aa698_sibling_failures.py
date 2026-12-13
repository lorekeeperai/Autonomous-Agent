"""A child's verification says whose failures it saw.

Stories that write one repository tree build and test in it side by side, so a child can report
failing tests whose file another story is still writing. The fan-out record carries, per story,
`shared_tree_with` - the other assigned stories whose write set lies in a tree this story writes -
and `sibling` - the entries of `failing` whose file is in one of those stories' write sets and not
in the story's own. The story's own failures stay its own; a failure whose file no write set names
stays unmarked.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.nodes.dev_pool import mark_sibling_failures, tree_of
from autonomous_agent.nodes.render import _verification_section
from autonomous_agent.nodes.terminal import _story_verification_line

WRITES = {
    "S-1": [
        "scratch/repo-a/src/store/request.js",
        "scratch/repo-a/test/unit/store/request.test.js",
    ],
    "S-2": ["scratch/repo-a/src/jobs/sweep.js", "scratch/repo-a/test/unit/jobs/sweep.test.js"],
    "S-3": ["scratch/repo-b/src/api/routes.js"],
    "S-4": ["repo-start/src/main.js"],
}


def _record(failing: list[str], failed: int | None = None) -> dict[str, Any]:
    return {
        "built": True,
        "tests_run": 40,
        "tests_failed": len(failing) if failed is None else failed,
        "failing": list(failing),
        "repaired": [],
        "module_scope": [],
    }


def test_a_tree_is_a_clone_or_a_top_level_directory() -> None:
    assert tree_of("scratch/repo-a/src/x.js") == "scratch/repo-a"
    assert tree_of("repo-start/src/main.js") == "repo-start"
    assert tree_of("svc-alpha/") == "svc-alpha"
    assert tree_of("") == ""


def test_failures_in_a_siblings_files_are_marked_and_the_tree_mates_listed() -> None:
    verification = {
        "S-1": _record(
            [
                "test/unit/jobs/sweep.test.js#lock released",
                "test/unit/jobs/sweep.test.js#result is returned",
                "test/unit/store/request.test.js#refuses a duplicate",
            ],
            failed=5,
        ),
        "S-2": _record([]),
        "S-3": _record([]),
        "S-4": _record([]),
    }

    marked = mark_sibling_failures(verification, WRITES)

    assert marked["S-1"]["shared_tree_with"] == ["S-2"]
    assert marked["S-1"]["sibling"] == [
        {"test": "test/unit/jobs/sweep.test.js#lock released", "story": "S-2"},
        {"test": "test/unit/jobs/sweep.test.js#result is returned", "story": "S-2"},
    ]
    # The story's own failure stays its own: reported, not marked.
    assert marked["S-1"]["failing"] == verification["S-1"]["failing"]
    assert marked["S-1"]["tests_failed"] == 5
    # The sibling shares the tree too and has nothing to mark; the others share no tree.
    assert marked["S-2"]["shared_tree_with"] == ["S-1"] and marked["S-2"]["sibling"] == []
    assert "shared_tree_with" not in marked["S-3"] and "sibling" not in marked["S-4"]
    # The input is not changed.
    assert "sibling" not in verification["S-1"]


def test_a_class_named_failure_is_matched_to_the_file_that_declares_it() -> None:
    writes = {
        "S-1": ["svc-alpha/src/main/java/com/x/alpha/Ledger.java"],
        "S-2": ["svc-alpha/src/test/java/com/x/alpha/SweepTest.java"],
    }
    verification = {
        "S-1": _record(["com.x.alpha.SweepTest#releases", "com.x.alpha.OtherTest#runs"]),
        "S-2": _record([]),
    }

    marked = mark_sibling_failures(verification, writes)

    assert marked["S-1"]["sibling"] == [{"test": "com.x.alpha.SweepTest#releases", "story": "S-2"}]


def test_a_directory_write_set_claims_the_files_under_it() -> None:
    writes = {"S-1": ["scratch/repo-a/src/store/"], "S-2": ["scratch/repo-a/test/unit/jobs/"]}
    verification = {"S-1": _record(["test/unit/jobs/sweep.test.js#x", "src/store/a.test.js#y"])}

    marked = mark_sibling_failures(verification, writes)

    assert marked["S-1"]["shared_tree_with"] == ["S-2"]
    assert marked["S-1"]["sibling"] == [{"test": "test/unit/jobs/sweep.test.js#x", "story": "S-2"}]


def test_a_failure_in_another_tree_or_in_nobodys_files_is_not_marked() -> None:
    verification = {
        "S-1": _record(["src/api/routes.js#in another tree", "test/unit/elsewhere.test.js#x"]),
        "S-3": _record([]),
    }

    marked = mark_sibling_failures(verification, WRITES)

    assert marked["S-1"]["sibling"] == [] and marked["S-1"]["shared_tree_with"] == ["S-2"]
    # A record that is not a mapping, and a story without a write set, are carried as they are.
    odd = mark_sibling_failures({"S-9": _record(["a.test.js#x"]), "S-8": "n/a"}, WRITES)  # type: ignore[dict-item]
    assert "shared_tree_with" not in odd["S-9"] and "sibling" not in odd["S-9"]
    assert odd["S-8"] == "n/a"


def test_the_rendered_plan_and_the_status_line_say_so() -> None:
    marked = mark_sibling_failures(
        {"S-1": _record(["test/unit/jobs/sweep.test.js#lock released"]), "S-2": _record([])}, WRITES
    )

    section = _verification_section(None, marked)
    assert "| Story | Built | Tests run | Failed | Repaired | Modules |" in section
    assert "`S-1`: 1 of its failing tests is in a file `S-2` writes" in section
    assert "shared a tree with `S-2`" in section

    line = _story_verification_line({"developer_fan_out": {"verification": marked}})  # type: ignore[arg-type]
    assert line.endswith("· 1 failure in a sibling story's files (S-1)")

    # Nothing marked: both renderings carry no sibling note.
    plain = {"S-1": _record([]), "S-2": _record([])}
    quiet = mark_sibling_failures(plain, WRITES)
    assert _verification_section(None, quiet) == _verification_section(None, plain)
    assert _story_verification_line(
        {"developer_fan_out": {"verification": quiet}}  # type: ignore[arg-type]
    ) == _story_verification_line(
        {"developer_fan_out": {"verification": plain}}  # type: ignore[arg-type]
    )
