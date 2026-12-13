"""The insights document and its state file live in the spec directory.

A refresh writes there and nowhere else. A copy left under `docs/` is refused by name, so a
refresh can never update the wrong one."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autonomous_agent import processes
from tests.harness.insights_tool import insights

ROOT = Path(__file__).resolve().parents[2]
NEW_DOCUMENT = ".sdd/insights.md"
NEW_STATE = ".sdd/insights.state.json"
OLD_DOCUMENT = "docs/insights.md"
OLD_STATE = "docs/insights.state.json"
#: Every package at the root of the checkout, the suites' own included.
PACKAGES = tuple(sorted(p.name for p in ROOT.iterdir() if (p / "__init__.py").is_file()))

ENTRY = """\
# Insights

## Summary

| id | Tip | Category | Strength | Last confirmed |
|---|---|---|---|---|
| I-01 | Do the thing | Layout | observed once | 20/11/2026 |

## Layout

### I-01 — Do the thing

- **Category:** Layout
- **Tip:** Do the thing; it buys time.
- **Example:** one run.
- **Evidence:** `notes.md:1`
- **Strength:** observed once
- **Dates:** first recorded 20/11/2026 · last confirmed 20/11/2026

## Refresh log

- 20/11/2026: first version.
"""


def _git(*args: str) -> str:
    done = processes.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False
    )
    return done.stdout


def _tree(root: Path, *, document: str = NEW_DOCUMENT) -> Path:
    (root / "notes.md").write_text("a note\n", encoding="utf-8")
    target = root / document
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ENTRY, encoding="utf-8")
    return target


def test_the_document_and_the_state_file_are_under_sdd_and_tracked() -> None:
    for name in (NEW_DOCUMENT, NEW_STATE):
        assert (ROOT / name).is_file(), name
    for name in (OLD_DOCUMENT, OLD_STATE):
        assert not (ROOT / name).exists(), f"{name} is the retired place"
    if not _git("rev-parse", "--git-dir").strip():
        pytest.skip("not a git checkout")
    tracked = set(_git("ls-files", NEW_DOCUMENT, NEW_STATE, OLD_DOCUMENT, OLD_STATE).split())
    assert tracked == {NEW_DOCUMENT, NEW_STATE}
    for name in (NEW_DOCUMENT, NEW_STATE):
        # --no-index: ask the ignore rules themselves, whatever the index holds.
        ignored = processes.run(
            ["git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", name], check=False
        )
        assert ignored.returncode == 1, f"{name} must not match an ignore rule"


def test_the_tool_reads_and_writes_under_sdd_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert insights.DOCUMENT == NEW_DOCUMENT
    assert insights.STATE_FILE == NEW_STATE
    _tree(tmp_path)
    # `check` with no path reads the document in the spec directory.
    assert insights.main(["check", "--root", str(tmp_path)]) == 0
    assert "insights check: OK - 1 insight(s)" in capsys.readouterr().out
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert insights.main(["mark", "--root", str(tmp_path)]) == 0
    after = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert after - before == {tmp_path / NEW_STATE}
    assert not (tmp_path / "docs").exists()
    assert f"insights mark: {NEW_STATE}" in capsys.readouterr().out
    state = json.loads((tmp_path / NEW_STATE).read_text(encoding="utf-8"))
    assert "timestamp" in state
    # `collect` reads the watermark it just wrote.
    assert insights.collect(tmp_path)["since"] == state["timestamp"]


@pytest.mark.parametrize("retired", [OLD_DOCUMENT, OLD_STATE])
@pytest.mark.parametrize("command", ["collect", "check", "mark"])
def test_a_file_at_the_retired_place_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], retired: str, command: str
) -> None:
    _tree(tmp_path)
    left = tmp_path / retired
    left.parent.mkdir(parents=True, exist_ok=True)
    left.write_text("{}" if retired.endswith(".json") else ENTRY, encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert insights.main([command, "--root", str(tmp_path)]) != 0
    captured = capsys.readouterr()
    said = captured.out + captured.err
    assert (
        f"insights: {retired} is the retired place (20/11/2026) - the document lives at "
        f"{NEW_DOCUMENT}" in said
    )
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_every_link_of_the_moved_document_resolves() -> None:
    document = ROOT / NEW_DOCUMENT
    report = insights.check(document, root=ROOT)
    assert report.errors == []
    assert report.insights > 0
    # A Markdown link, if the document holds one, is relative to the document's own directory.
    text = document.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
        if "://" in target or target.startswith("mailto:"):
            continue
        assert (
            document.parent / target
        ).exists(), f"{NEW_DOCUMENT}: link {target} does not resolve"
    # The paste-in prompt names the document where it lives.
    prompt = text.split("```text", 1)[1].split("```", 1)[0]
    assert NEW_DOCUMENT in prompt
    assert OLD_DOCUMENT not in text


def test_no_package_names_the_old_paths() -> None:
    assert {"autonomous_agent", "extensions"} <= set(PACKAGES)
    hits: list[str] = []
    for package in PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            if "tests" in path.parts or "runs" in path.parts:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if "docs/insights" in line and "AA-957" not in line and "RETIRED" not in line:
                    hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert hits == [], "\n".join(hits)
    assert insights.RETIRED_DOCUMENT == OLD_DOCUMENT
    assert insights.RETIRED_STATE_FILE == OLD_STATE


def test_the_tool_runs_as_a_script_from_sdd_and_the_module_is_gone(tmp_path: Path) -> None:
    """The tool itself lives in the spec directory, and no package of the checkout holds a module
    of its name."""
    import sys
    import tomllib

    script = ROOT / ".sdd" / "insights.py"
    assert script.is_file()
    for package in PACKAGES:
        assert not (ROOT / package / "insights.py").exists(), package
    # Stdlib only: it runs as a script, with no package of this repository importable.
    source = script.read_text(encoding="utf-8")
    packages = "|".join(re.escape(package) for package in PACKAGES)
    assert not re.search(rf"^\s*(from|import) ({packages})\b", source, re.MULTILINE)
    # From another working directory it still finds the checkout it lives in...
    done = processes.run(
        [sys.executable, "-I", str(script), "check"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert re.search(r"insights check: OK - \d+ insight\(s\), 0 warning\(s\)", done.stdout)
    # ...and --root still names another one.
    _tree(tmp_path)
    done = processes.run(
        [sys.executable, "-I", str(script), "mark", "--root", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / NEW_STATE).is_file()
    # No built distribution lists it: the wheel takes packages only, and its directory is not one.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = project["tool"]["setuptools"]["packages"]["find"]["include"]
    assert not any(name.startswith(".sdd") or "insights" in name for name in found)
    assert not (ROOT / ".sdd" / "__init__.py").exists()
    # The type checker reads it by its own command (mypy takes packages or files, not both), and
    # the configuration says which.
    assert "files" not in project["tool"]["mypy"]
    assert "mypy .sdd/insights.py" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
