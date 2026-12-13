"""The status page lists the changed files and points to the patch file for the hunks.

The workspace-diff section keeps its heading and the complete list of changed files; the hunks are
read from `diff.patch` beside the page. A run whose directory holds no patch file keeps the hunks
in the page.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.harness.abx_flow import _BUILD_LINE, _TESTS_FAILED, _TESTS_PASSED
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.nodes import terminal
from autonomous_agent.nodes.diff import (
    DIFF_FILE_LINE_BUDGET,
    DIFF_LINE_BUDGET,
    DiffRendering,
    origin_patches,
    render_workspace_diff,
)
from autonomous_agent.nodes.terminal import (
    HUNKS_HEADING,
    HUNKS_IN_PATCH,
    PATCH_FILE,
    build_run_report,
    hunks_pointer,
)

FILES = {
    "src/billing/invoice.py": "".join(f"line_{n} = {n}\n" for n in range(40)),
    "src/billing/tax.py": "RATE = 0.2\n",
    "tests/test_invoice.py": "".join(f"def test_{n}():\n    assert True\n" for n in range(12)),
}

REPORT = {"build_ok": True, "tests_passed": 3, "tests_failed": 0, "failures": []}


def _ledger(tmp_path: Path) -> RunLedger:
    led = new_run(
        Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path), "AA_IMPLEMENT_CODE": "1"}
        ),
        "r1",
    )
    workspace = Path(led["workspace"])
    for relative, content in FILES.items():
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return led


def _rendering(led: RunLedger) -> DiffRendering:
    return render_workspace_diff(Path(led["workspace"]), origin_patches(led))


def _files_changed(text: str) -> str:
    """The `### Files changed` block of a rendering or a page: its heading to the closing fence."""
    start = text.index("### Files changed (")
    return text[start : text.index("\n```\n", text.index("```\n", start) + 4) + 5]


async def _page(led: RunLedger) -> str:
    await build_run_report(led).invoke_async(json.dumps(REPORT), led)
    return (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")


def _diff_section(page: str) -> str:
    return page[page.index("## Workspace diff") :]


async def test_the_page_lists_every_changed_file_and_holds_no_hunk_line(tmp_path: Path) -> None:
    led = _ledger(tmp_path)

    page = await _page(led)

    patch = (Path(led["run_dir"]) / PATCH_FILE).read_text(encoding="utf-8")
    section = _diff_section(page)
    assert "## Workspace diff — authoritative" in page
    assert f"### Files changed ({len(FILES)}, complete)" in section
    for relative in FILES:
        assert relative in section
    assert not [
        line for line in page.splitlines() if line.startswith(("@@", "diff --git", "+line_"))
    ]
    assert HUNKS_HEADING not in page
    assert PATCH_FILE == "diff.patch"
    assert (
        f"The hunks are in `diff.patch` beside this page ({len(patch.splitlines()):,} lines)."
        in section.splitlines()
    )


async def test_the_files_changed_list_is_the_rendering_s_own(tmp_path: Path) -> None:
    led = _ledger(tmp_path)

    page = await _page(led)

    assert _files_changed(page) == _files_changed(_rendering(led).shown)


async def test_the_page_is_shorter_by_at_least_the_hunks(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    shown = _rendering(led).shown
    hunks = shown[shown.index(HUNKS_HEADING) :]
    assert "@@" in hunks

    page = await _page(led)
    (Path(led["run_dir"]) / PATCH_FILE).unlink()
    before = terminal._diff_section_of(_rendering(led), Path(led["run_dir"]))

    assert hunks in before
    assert len(before) - len(_diff_section(page)) >= len(hunks) - len(hunks_pointer(10_000))
    assert len(before.splitlines()) - len(_diff_section(page).splitlines()) >= (
        len(hunks.splitlines()) - 3
    )


async def test_the_budget_wording_goes_with_the_hunks(tmp_path: Path) -> None:
    led = _ledger(tmp_path)

    section = _diff_section(await _page(led))

    assert "The file inventory is complete." in section
    assert "Bounded rendering" not in section
    assert f"capped at {DIFF_LINE_BUDGET}" not in section
    assert f"{DIFF_FILE_LINE_BUDGET} per file" not in section
    assert "line budgets" not in section
    assert "The complete patch, with nothing withheld, is `diff.patch` in the run directory." in (
        section
    )


async def test_a_run_without_a_patch_file_keeps_the_hunks_in_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    led = _ledger(tmp_path)
    rendering = _rendering(led)
    monkeypatch.setattr(terminal, "write_diff_artifact", lambda ledger: rendering)

    page = await _page(led)

    assert not (Path(led["run_dir"]) / PATCH_FILE).exists()
    assert rendering.shown in page
    assert HUNKS_HEADING in page
    assert [line for line in page.splitlines() if line.startswith("@@")]
    assert "beside this page" not in page


async def test_the_headline_regexes_still_match_the_page(tmp_path: Path) -> None:
    page = await _page(_ledger(tmp_path))

    build = _BUILD_LINE.search(page)
    passed, failed = _TESTS_PASSED.search(page), _TESTS_FAILED.search(page)
    assert build is not None and build["build"].strip() == "ok"
    assert passed is not None and passed["n"] == "3"
    assert failed is not None and failed["n"] == "0"


def test_the_pointer_states_the_count_only_when_it_is_known() -> None:
    assert HUNKS_IN_PATCH == "The hunks are in `diff.patch` beside this page"
    assert hunks_pointer(1_234) == "The hunks are in `diff.patch` beside this page (1,234 lines)."
    assert hunks_pointer(1) == "The hunks are in `diff.patch` beside this page (1 line)."
    assert hunks_pointer(None) == "The hunks are in `diff.patch` beside this page."


def test_a_rendering_without_hunks_is_placed_as_it_is(tmp_path: Path) -> None:
    (tmp_path / PATCH_FILE).write_text("nothing\n", encoding="utf-8")
    empty = DiffRendering(
        shown="## Workspace diff — authoritative\n\nNo changes: nothing differs.",
        full="nothing\n",
        files=0,
        truncated=False,
    )

    section = terminal._diff_section_of(empty, tmp_path)

    assert section.startswith(empty.shown)
    assert "beside this page" not in section
