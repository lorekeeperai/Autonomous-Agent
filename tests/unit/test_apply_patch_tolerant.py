"""`local_tree.apply_patch` - a duplicate added file never refuses a whole patch.

Two parallel stories that each add the same new file: the first lands, and `git apply` alone would
refuse the second whole (`… already exists in working directory`). Every test here runs real `git` on
repositories under `tmp_path`.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from extensions.agentcore import local_tree
from tests.unit.test_dispatcher_origin import _landed_events, _story_patch, _with_origin
from tests.unit.test_local_tree_members import _estate, _members


def _git(*args: str, cwd: Path) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {' '.join(args)}: {proc.stderr}"
    return proc.stdout


def _tree(root: Path) -> Path:
    root.mkdir(parents=True)
    _git("init", "-q", cwd=root)
    (root / "README.md").write_text("hello\n", encoding="utf-8")
    _git("add", "-A", cwd=root)
    _git("commit", "-q", "-m", "pin", cwd=root)
    return root


def _add(rel: str, body: str) -> str:
    return local_tree.new_file_section(rel, body)


README_CHANGE = (
    "diff --git a/README.md b/README.md\n"
    "--- a/README.md\n"
    "+++ b/README.md\n"
    "@@ -1 +1 @@\n"
    "-hello\n"
    "+hello, world\n"
)
BAD_CHANGE = (
    "diff --git a/README.md b/README.md\n"
    "--- a/README.md\n"
    "+++ b/README.md\n"
    "@@ -1 +1 @@\n"
    "-a line the file never held\n"
    "+changed\n"
)
SHARED = "src/shared/Helper.txt"
SHARED_BODY = "one\ntwo\n"


def test_added_files_names_new_file_blocks_only() -> None:
    text = _add(SHARED, SHARED_BODY) + README_CHANGE + _add("empty.txt", "")
    assert local_tree.added_files(text) == [SHARED, "empty.txt"]
    assert local_tree.added_files(README_CHANGE) == []


def test_a_clean_patch_applies_as_today(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "t")
    result = local_tree.apply_patch(
        local_tree.run_git, _add(SHARED, SHARED_BODY) + README_CHANGE, tree
    )
    assert result.applied is True and result.files == 2 and result.error == ""
    assert result.skipped_identical == [] and result.kept_existing == []
    assert (tree / SHARED).read_text(encoding="utf-8") == SHARED_BODY
    assert result.as_dict() == {
        "applied": True,
        "files": 2,
        "skipped_identical": [],
        "kept_existing": [],
        "error": "",
    }


def test_an_identical_duplicate_is_skipped_and_the_rest_applies(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "t")
    assert local_tree.apply_patch(local_tree.run_git, _add(SHARED, SHARED_BODY), tree).applied
    result = local_tree.apply_patch(
        local_tree.run_git, _add(SHARED, SHARED_BODY) + README_CHANGE, tree
    )
    assert result.applied is True, result.error
    assert result.skipped_identical == [SHARED] and result.kept_existing == []
    assert result.files == 1
    assert (tree / "README.md").read_text(encoding="utf-8") == "hello, world\n"


def test_an_identical_duplicate_without_a_final_newline_is_skipped(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "t")
    (tree / "x.txt").write_text("no newline", encoding="utf-8")
    result = local_tree.apply_patch(local_tree.run_git, _add("x.txt", "no newline"), tree)
    assert result.applied is True and result.skipped_identical == ["x.txt"]
    # The same text with a final newline is a different file.
    other = local_tree.apply_patch(local_tree.run_git, _add("x.txt", "no newline\n"), tree)
    assert other.applied is True and other.kept_existing == ["x.txt"]
    assert (tree / "x.txt").read_text(encoding="utf-8") == "no newline"


def test_a_patch_of_only_identical_duplicates_is_a_landing(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "t")
    patch = _add(SHARED, SHARED_BODY) + _add("empty.txt", "")
    assert local_tree.apply_patch(local_tree.run_git, patch, tree).applied
    again = local_tree.apply_patch(local_tree.run_git, patch, tree)
    assert again.applied is True and again.files == 0
    assert again.skipped_identical == [SHARED, "empty.txt"]


def test_a_differing_duplicate_keeps_the_tree_and_applies_the_rest(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "t")
    assert local_tree.apply_patch(local_tree.run_git, _add(SHARED, SHARED_BODY), tree).applied
    result = local_tree.apply_patch(
        local_tree.run_git, _add(SHARED, "another version\n") + README_CHANGE, tree
    )
    assert result.applied is True, result.error
    assert result.kept_existing == [SHARED] and result.skipped_identical == []
    assert (tree / SHARED).read_text(encoding="utf-8") == SHARED_BODY, "the tree's version stays"
    assert (tree / "README.md").read_text(encoding="utf-8") == "hello, world\n"


def test_any_other_failure_is_refused_whole(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "t")
    refused = local_tree.apply_patch(local_tree.run_git, BAD_CHANGE, tree)
    assert refused.applied is False and "README.md" in refused.error
    # A duplicate does not excuse a broken hunk elsewhere: nothing of the patch lands.
    assert local_tree.apply_patch(local_tree.run_git, _add(SHARED, SHARED_BODY), tree).applied
    mixed = local_tree.apply_patch(
        local_tree.run_git, _add(SHARED, SHARED_BODY) + _add("new.txt", "n\n") + BAD_CHANGE, tree
    )
    assert mixed.applied is False and mixed.error
    assert not (tree / "new.txt").exists()
    assert (tree / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_materialise_reapplies_landed_overlapping_patches(tmp_path: Path) -> None:
    source = _tree(tmp_path / "source")
    pin = _git("rev-parse", "HEAD", cwd=source).strip()
    first = tmp_path / "s1.patch"
    first.write_text(_add(SHARED, SHARED_BODY), encoding="utf-8")
    second = tmp_path / "s2.patch"
    second.write_text(_add(SHARED, SHARED_BODY) + README_CHANGE, encoding="utf-8")
    third = tmp_path / "s3.patch"
    third.write_text(_add(SHARED, "differs\n") + _add("other.txt", "o\n"), encoding="utf-8")
    report = local_tree.materialise(
        local_tree.TreeOrigin(str(source), pin, (str(first), str(second), str(third))),
        tmp_path / "tree",
    )
    assert [p["applied"] for p in report.patches] == [True, True, True], report.patches
    assert report.patches[0] == {"path": str(first), "applied": True, "error": ""}
    assert report.patches[1]["skipped_identical"] == [SHARED]
    assert report.patches[2]["kept_existing"] == [SHARED]
    tree = tmp_path / "tree"
    assert (tree / "README.md").read_text(encoding="utf-8") == "hello, world\n"
    assert (tree / "other.txt").read_text(encoding="utf-8") == "o\n"
    assert (tree / SHARED).read_text(encoding="utf-8") == SHARED_BODY


def _beta_add(body: str, extra: str = "") -> str:
    return (
        "diff --git a/beta/new.txt b/beta/new.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/beta/new.txt\n"
        "@@ -0,0 +1,1 @@\n"
        f"+{body}\n" + extra
    )


def test_land_multi_sections_tolerate_a_duplicate_added_file(tmp_path: Path) -> None:
    bare, pins = _estate(tmp_path)
    members = _members(bare, pins)
    root = tmp_path / "root"
    local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), members), root
    )
    assert local_tree.land_multi(root, members, _beta_add("hello"))[0]["applied"]
    extra = (
        "diff --git a/beta/README.md b/beta/README.md\n"
        "--- a/beta/README.md\n"
        "+++ b/beta/README.md\n"
        "@@ -1 +1 @@\n"
        "-# beta\n"
        "+# beta, changed\n"
    )
    [same] = local_tree.land_multi(root, members, _beta_add("hello", extra))
    assert same["applied"] is True and same["skipped_identical"] == ["new.txt"], same
    assert "kept_existing" not in same, "an empty list stays off the result"
    assert (root / "scratch" / "beta" / "README.md").read_text(
        encoding="utf-8"
    ) == "# beta, changed\n"
    [kept] = local_tree.land_multi(root, members, _beta_add("other"))
    assert kept["applied"] is True and kept["kept_existing"] == ["new.txt"], kept
    assert (root / "scratch" / "beta" / "new.txt").read_text(encoding="utf-8") == "hello\n"


def test_dispatcher_landing_event_carries_the_lists_and_partial_on_kept_existing(
    tmp_path: Path,
) -> None:
    same = _add("NEW.txt", "shared\n")
    d, ledger, _ = _with_origin(
        tmp_path,
        {
            "developer[S-1]": same,
            "developer[S-2]": same + _add("S2.txt", "two\n"),
            "developer[S-3]": _add("NEW.txt", "a different version\n") + _add("S3.txt", "3\n"),
        },
    )
    for story in ("S-1", "S-2"):
        asyncio.run(d.build_child(story).invoke_async(f"build {story}"))
    events = _landed_events(ledger)
    assert [e["applied"] for e in events] == [True, True]
    assert "skipped_identical" not in events[0] and "kept_existing" not in events[0]
    assert events[1]["skipped_identical"] == ["NEW.txt"] and "kept_existing" not in events[1]
    assert "partial" not in ledger, "an identical duplicate alone is a full landing"
    assert d.landed == [_story_patch(ledger, "S-1"), _story_patch(ledger, "S-2")]
    asyncio.run(d.build_child("S-3").invoke_async("build S-3"))
    third = _landed_events(ledger)[2]
    assert third["applied"] is True and third["kept_existing"] == ["NEW.txt"]
    workspace = Path(ledger["workspace"])
    assert (workspace / "S3.txt").exists()
    assert (workspace / "NEW.txt").read_text(encoding="utf-8") == "shared\n"
    [entry] = ledger["partial"]["landing"]
    assert entry["story"] == "S-3" and entry["error"] == "kept existing: NEW.txt"
    assert ledger["complete"] is False
